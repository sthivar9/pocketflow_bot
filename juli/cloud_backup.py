from __future__ import annotations

import base64
import gzip
import hashlib
import hmac
import json
import logging
import os
import sqlite3
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable
from urllib.parse import quote, urlparse

import httpx

from juli.config import BotConfig
from juli.tools.security import make_http_timeout, redact_secrets

logger = logging.getLogger(__name__)

MANIFEST_VERSION = 2
STATE_FILENAME = ".cloud_backup_state.json"
_EMPTY_PAYLOAD_SHA256 = hashlib.sha256(b"").hexdigest()
_PBKDF2_ITERATIONS = 200_000


class CloudBackupError(RuntimeError):
    """Raised when a cloud backup, restore, integrity, or decryption operation fails."""


@dataclass(frozen=True)
class UploadResult:
    status: str  # "ok" | "skipped_unchanged" | "blocked_empty" | "off"
    uploaded_dbs: tuple[str, ...] = ()
    stored_bytes: int = 0
    manifest_timestamp: str = ""
    message: str = ""


@dataclass(frozen=True)
class RestoreResult:
    status: str  # "restored" | "not_found" | "local_exists" | "off"
    restored_dbs: tuple[str, ...] = ()
    manifest_timestamp: str = ""
    schema_version: int = 0
    restored_bytes: int = 0
    details: dict[str, dict] = field(default_factory=dict)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _hmac_sha256(key: bytes, msg: str) -> bytes:
    return hmac.new(key, msg.encode("utf-8"), hashlib.sha256).digest()


def _sign_v4_key(secret_key: str, date_stamp: str, region: str, service: str = "s3") -> bytes:
    k_date = _hmac_sha256(("AWS4" + secret_key).encode("utf-8"), date_stamp)
    k_region = _hmac_sha256(k_date, region)
    k_service = _hmac_sha256(k_region, service)
    return _hmac_sha256(k_service, "aws4_request")


def _encode_path(path: str) -> str:
    return "/".join(quote(seg, safe="-_.~") for seg in path.split("/"))


def _strip_xml_ns(tag: str) -> str:
    return tag.split("}", 1)[1] if "}" in tag else tag


def _derive_fernet_key(passphrase: str, salt: bytes) -> bytes:
    try:
        from cryptography.hazmat.primitives import hashes
        from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
    except ImportError as exc:
        raise CloudBackupError(
            "Client-side backup encryption requires the 'cryptography' package."
        ) from exc

    kdf = PBKDF2HMAC(
        algorithm=hashes.SHA256(),
        length=32,
        salt=salt,
        iterations=_PBKDF2_ITERATIONS,
    )
    return base64.urlsafe_b64encode(kdf.derive(passphrase.encode("utf-8")))


def _encrypt_bytes(data: bytes, passphrase: str) -> tuple[bytes, str]:
    try:
        from cryptography.fernet import Fernet
    except ImportError as exc:
        raise CloudBackupError(
            "Client-side backup encryption requires the 'cryptography' package."
        ) from exc

    salt = os.urandom(16)
    key = _derive_fernet_key(passphrase, salt)
    token = Fernet(key).encrypt(data)
    return token, salt.hex()


def _decrypt_bytes(token: bytes, passphrase: str, salt_hex: str) -> bytes:
    if not passphrase:
        raise CloudBackupError(
            "Remote backup is encrypted, but BACKUP_ENCRYPTION_KEY is not set."
        )
    if not salt_hex:
        raise CloudBackupError("Encrypted backup manifest is missing encryption_salt.")
    try:
        from cryptography.fernet import Fernet, InvalidToken
    except ImportError as exc:
        raise CloudBackupError(
            "Encrypted backup restore requires the 'cryptography' package."
        ) from exc

    try:
        salt = bytes.fromhex(salt_hex)
        key = _derive_fernet_key(passphrase, salt)
        return Fernet(key).decrypt(token)
    except (ValueError, InvalidToken) as exc:
        raise CloudBackupError(
            "Failed to decrypt cloud backup (wrong BACKUP_ENCRYPTION_KEY or corrupted data)."
        ) from exc


def _redact_exc(exc: Exception | str, secrets: Iterable[str]) -> str:
    return redact_secrets(str(exc), secrets)


class S3BackupClient:
    """Minimal path-style AWS SigV4 S3-compatible client for Backblaze B2, R2, and S3."""

    def __init__(
        self,
        *,
        endpoint: str,
        region: str,
        bucket: str,
        access_key: str,
        secret_key: str,
        timeout: float = 20.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.endpoint = endpoint.rstrip("/")
        self.region = region or "us-east-1"
        self.bucket = bucket.strip("/")
        self.access_key = access_key
        self.secret_key = secret_key
        self._secrets = (access_key, secret_key)
        parsed = urlparse(self.endpoint)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise CloudBackupError(f"Invalid S3 endpoint URL: {self.endpoint!r}")
        self._host = parsed.netloc
        self._base_path = parsed.path.rstrip("/")
        self._owns_client = client is None
        self._client = client or httpx.Client(
            timeout=make_http_timeout(connect=5.0, read=timeout, write=timeout, pool=5.0)
        )

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> S3BackupClient:
        return self

    def __exit__(self, *_args) -> None:
        self.close()

    def _build_signed_headers(
        self,
        method: str,
        canonical_uri: str,
        canonical_query: str,
        payload: bytes,
        extra_headers: dict[str, str] | None = None,
    ) -> dict[str, str]:
        now = _utc_now()
        amz_date = now.strftime("%Y%m%dT%H%M%SZ")
        date_stamp = now.strftime("%Y%m%d")
        payload_hash = _sha256_hex(payload) if payload else _EMPTY_PAYLOAD_SHA256

        headers: dict[str, str] = {
            "host": self._host,
            "x-amz-content-sha256": payload_hash,
            "x-amz-date": amz_date,
        }
        if extra_headers:
            for k, v in extra_headers.items():
                headers[k.lower()] = v.strip()

        sorted_keys = sorted(headers.keys())
        canonical_headers = "".join(f"{k}:{headers[k]}\n" for k in sorted_keys)
        signed_headers = ";".join(sorted_keys)

        canonical_request = "\n".join(
            [
                method.upper(),
                canonical_uri,
                canonical_query,
                canonical_headers,
                signed_headers,
                payload_hash,
            ]
        )
        credential_scope = f"{date_stamp}/{self.region}/s3/aws4_request"
        string_to_sign = "\n".join(
            [
                "AWS4-HMAC-SHA256",
                amz_date,
                credential_scope,
                _sha256_hex(canonical_request.encode("utf-8")),
            ]
        )
        signing_key = _sign_v4_key(self.secret_key, date_stamp, self.region)
        signature = hmac.new(signing_key, string_to_sign.encode("utf-8"), hashlib.sha256).hexdigest()

        auth_header = (
            f"AWS4-HMAC-SHA256 Credential={self.access_key}/{credential_scope}, "
            f"SignedHeaders={signed_headers}, Signature={signature}"
        )
        req_headers = {k: v for k, v in headers.items() if k != "host"}
        req_headers["authorization"] = auth_header
        return req_headers

    def _canonical_uri(self, key: str = "") -> str:
        clean_key = key.lstrip("/")
        if clean_key:
            path = f"{self._base_path}/{self.bucket}/{clean_key}"
        else:
            path = f"{self._base_path}/{self.bucket}"
        if not path.startswith("/"):
            path = "/" + path
        return _encode_path(path)

    def _request(
        self,
        method: str,
        key: str = "",
        *,
        params: dict[str, str] | None = None,
        payload: bytes = b"",
        content_type: str | None = None,
    ) -> httpx.Response:
        canonical_uri = self._canonical_uri(key)
        canonical_query = ""
        if params:
            encoded_pairs = sorted(
                (quote(str(k), safe="-_.~"), quote(str(v), safe="-_.~"))
                for k, v in params.items()
            )
            canonical_query = "&".join(f"{k}={v}" for k, v in encoded_pairs)

        extra: dict[str, str] = {}
        if content_type:
            extra["content-type"] = content_type

        headers = self._build_signed_headers(method, canonical_uri, canonical_query, payload, extra)
        parsed = urlparse(self.endpoint)
        url = f"{parsed.scheme}://{parsed.netloc}{canonical_uri}"
        if canonical_query:
            url = f"{url}?{canonical_query}"

        try:
            return self._client.request(method, url, headers=headers, content=payload if payload else None)
        except Exception as exc:
            safe_msg = _redact_exc(exc, self._secrets)
            raise CloudBackupError(f"S3 {method} {key or '/'} failed: {safe_msg}") from None

    def put_object(self, key: str, data: bytes, *, content_type: str = "application/octet-stream") -> None:
        resp = self._request("PUT", key, payload=data, content_type=content_type)
        if resp.status_code not in {200, 201, 204}:
            safe_body = _redact_exc(resp.text[:300], self._secrets)
            raise CloudBackupError(f"S3 PUT {key} returned HTTP {resp.status_code}: {safe_body}")

    def get_object(self, key: str) -> bytes | None:
        resp = self._request("GET", key)
        if resp.status_code == 404:
            return None
        if resp.status_code != 200:
            safe_body = _redact_exc(resp.text[:300], self._secrets)
            raise CloudBackupError(f"S3 GET {key} returned HTTP {resp.status_code}: {safe_body}")
        return resp.content

    def delete_object(self, key: str) -> None:
        resp = self._request("DELETE", key)
        if resp.status_code not in {200, 204, 404}:
            safe_body = _redact_exc(resp.text[:300], self._secrets)
            raise CloudBackupError(f"S3 DELETE {key} returned HTTP {resp.status_code}: {safe_body}")

    def list_objects(self, prefix: str) -> list[dict]:
        items: list[dict] = []
        continuation: str | None = None

        while True:
            params: dict[str, str] = {"list-type": "2", "prefix": prefix}
            if continuation:
                params["continuation-token"] = continuation
            resp = self._request("GET", "", params=params)
            if resp.status_code != 200:
                safe_body = _redact_exc(resp.text[:300], self._secrets)
                raise CloudBackupError(f"S3 LIST {prefix} returned HTTP {resp.status_code}: {safe_body}")

            try:
                root = ET.fromstring(resp.text)
            except ET.ParseError as exc:
                raise CloudBackupError(f"Invalid S3 ListObjectsV2 XML: {exc}") from None

            is_truncated = False
            next_token: str | None = None
            for child in root:
                tag = _strip_xml_ns(child.tag)
                if tag == "Contents":
                    entry: dict = {}
                    for sub in child:
                        sub_tag = _strip_xml_ns(sub.tag)
                        if sub_tag == "Key":
                            entry["key"] = (sub.text or "").strip()
                        elif sub_tag == "LastModified":
                            entry["last_modified"] = (sub.text or "").strip()
                        elif sub_tag == "Size":
                            try:
                                entry["size"] = int((sub.text or "0").strip())
                            except ValueError:
                                entry["size"] = 0
                    if entry.get("key"):
                        items.append(entry)
                elif tag == "IsTruncated":
                    is_truncated = (child.text or "").strip().lower() == "true"
                elif tag == "NextContinuationToken":
                    next_token = (child.text or "").strip() or None

            if not is_truncated or not next_token:
                break
            continuation = next_token

        return items


def _make_client(
    config: BotConfig,
    *,
    timeout: float = 20.0,
    client: httpx.Client | None = None,
) -> S3BackupClient:
    return S3BackupClient(
        endpoint=config.backup_s3_endpoint,
        region=config.backup_s3_region or "us-east-1",
        bucket=config.backup_bucket,
        access_key=config.backup_key_id,
        secret_key=config.backup_app_key,
        timeout=timeout,
        client=client,
    )


def _state_path(state_dir: Path) -> Path:
    return state_dir / STATE_FILENAME


def _load_state(state_dir: Path) -> dict[str, dict]:
    path = _state_path(state_dir)
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except Exception:
        logger.warning("Ignoring unreadable cloud backup state file: %s", path)
        return {}


def _save_state(state_dir: Path, state: dict[str, dict]) -> None:
    state_dir.mkdir(parents=True, exist_ok=True)
    target = _state_path(state_dir)
    tmp = target.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, target)


def verify_sqlite_integrity(db_path: Path) -> None:
    """Verify SQLite database passes PRAGMA integrity_check."""
    try:
        conn = sqlite3.connect(str(db_path), timeout=10)
        try:
            row = conn.execute("PRAGMA integrity_check;").fetchone()
        finally:
            conn.close()
    except sqlite3.Error as exc:
        raise CloudBackupError(f"SQLite integrity check failed for {db_path.name}: {exc}") from exc

    if not row or str(row[0]).lower() != "ok":
        raise CloudBackupError(f"SQLite integrity check failed for {db_path.name}: {row}")


def _sqlite_schema_version(db_path: Path) -> int:
    try:
        conn = sqlite3.connect(str(db_path), timeout=10)
        try:
            row = conn.execute("PRAGMA user_version;").fetchone()
            return int(row[0]) if row else 0
        finally:
            conn.close()
    except sqlite3.Error:
        return 0


def _conversations_db_has_data(db_path: Path) -> bool:
    """Return True if conversations.db contains any user messages or subscribers."""
    try:
        conn = sqlite3.connect(str(db_path), timeout=10)
        try:
            tables = {
                str(r[0])
                for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            }
            for tbl in ("messages", "subscribers"):
                if tbl in tables:
                    count = conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
                    if int(count) > 0:
                        return True
            return False
        finally:
            conn.close()
    except sqlite3.Error:
        return True  # Be conservative if unreadable


def snapshot_sqlite_file(src_path: str | Path, dest_path: str | Path) -> Path:
    """Create a consistent online snapshot of any SQLite file (e.g. juli_persona.db)."""
    src = Path(src_path).resolve()
    dest = Path(dest_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    ro_uri = f"file:{quote(str(src))}?mode=ro"
    try:
        src_conn = sqlite3.connect(ro_uri, uri=True, timeout=10)
    except sqlite3.Error:
        src_conn = sqlite3.connect(str(src), timeout=10)

    dst_conn = sqlite3.connect(str(dest), timeout=10)
    try:
        src_conn.backup(dst_conn)
    finally:
        dst_conn.close()
        src_conn.close()

    verify_sqlite_integrity(dest)
    return dest


def _manifest_key(prefix: str) -> str:
    return f"{prefix}/latest.json"


def _db_latest_key(prefix: str, db_name: str, encrypted: bool) -> str:
    ext = ".db.gz.enc" if encrypted else ".db.gz"
    return f"{prefix}/{db_name}/latest{ext}"


def _db_snapshot_prefix(prefix: str, db_name: str) -> str:
    return f"{prefix}/{db_name}/snapshots/"


def _fetch_manifest(s3: S3BackupClient, prefix: str) -> dict | None:
    raw = s3.get_object(_manifest_key(prefix))
    if raw is None:
        return None
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CloudBackupError(f"Invalid remote backup manifest JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise CloudBackupError("Invalid remote backup manifest structure (expected JSON object).")
    return data


def _prune_remote_snapshots(s3: S3BackupClient, prefix: str, db_name: str, keep: int) -> int:
    if keep <= 0:
        return 0
    objs = s3.list_objects(_db_snapshot_prefix(prefix, db_name))
    # Snapshot filenames embed UTC ISO compact timestamps, so lexicographical descending = newest first.
    objs.sort(key=lambda o: o["key"], reverse=True)
    deleted = 0
    for old in objs[keep:]:
        try:
            s3.delete_object(old["key"])
            deleted += 1
        except CloudBackupError as exc:
            logger.warning("Failed to prune old cloud snapshot %s: %s", old["key"], exc)
    return deleted


def upload_backup_bundle(
    config: BotConfig,
    *,
    conversations_snapshot_path: str | Path,
    conversations_schema_version: int | None = None,
    persona_db_path: str | Path | None = None,
    state_dir: str | Path | None = None,
    force: bool = False,
    timeout: float = 20.0,
    client: httpx.Client | None = None,
) -> UploadResult:
    """Upload changed SQLite snapshots (conversations.db and optional juli_persona.db) to S3 storage."""
    if not config.has_cloud_backup_config():
        return UploadResult(status="off")

    conv_snap = Path(conversations_snapshot_path)
    if not conv_snap.exists():
        raise CloudBackupError(f"Conversations snapshot not found: {conv_snap}")

    resolved_state_dir = Path(state_dir) if state_dir else conv_snap.parent
    prefix = config.backup_prefix.strip("/") or "juli/backups"
    state = _load_state(resolved_state_dir)
    now = _utc_now()
    stamp = now.strftime("%Y%m%dT%H%M%SZ")
    now_iso = now.replace(microsecond=0).isoformat()

    temp_persona_dir: tempfile.TemporaryDirectory[str] | None = None
    try:
        targets: list[tuple[str, Path, str, int, bool]] = []
        conv_schema = (
            conversations_schema_version
            if conversations_schema_version is not None
            else _sqlite_schema_version(conv_snap)
        )
        conv_has_data = _conversations_db_has_data(conv_snap)
        targets.append(("conversations", conv_snap, "conversations", conv_schema, conv_has_data))

        p_path = Path(persona_db_path) if persona_db_path else None
        if p_path and p_path.exists() and p_path.stat().st_size > 0:
            temp_persona_dir = tempfile.TemporaryDirectory(prefix="juli_persona_snap_")
            persona_snap = snapshot_sqlite_file(p_path, Path(temp_persona_dir.name) / "juli_persona.db")
            targets.append(("persona", persona_snap, "juli_persona", _sqlite_schema_version(persona_snap), True))

        pending: list[tuple[str, bytes, str, int, bool]] = []
        for db_name, snap_path, file_stem, schema_ver, has_data in targets:
            raw_bytes = snap_path.read_bytes()
            raw_sha = _sha256_hex(raw_bytes)
            prev_sha = (state.get(db_name) or {}).get("raw_sha256")
            if not force and prev_sha == raw_sha:
                continue
            pending.append((db_name, raw_bytes, file_stem, schema_ver, has_data))

        if not pending:
            return UploadResult(status="skipped_unchanged", message="All present databases unchanged.")

        with _make_client(config, timeout=timeout, client=client) as s3:
            remote_manifest = _fetch_manifest(s3, prefix)
            remote_dbs = dict((remote_manifest or {}).get("databases") or {})

            # Defense-in-depth: never overwrite a populated remote conversations DB with an empty local DB.
            if not force:
                for db_name, _raw_bytes, _stem, _schema, has_data in pending:
                    if db_name == "conversations" and not has_data and "conversations" in remote_dbs:
                        rem_entry = remote_dbs["conversations"]
                        remote_has_data = rem_entry.get("has_data")
                        if remote_has_data is True or (
                            remote_has_data is None and int(rem_entry.get("raw_bytes") or 0) > 0
                        ):
                            logger.error(
                                "Refusing to overwrite non-empty remote conversations backup with empty local DB."
                            )
                            return UploadResult(
                                status="blocked_empty",
                                message="Blocked empty local DB overwrite of non-empty remote backup.",
                            )

            encrypt_key = config.backup_encryption_key
            use_encryption = bool(encrypt_key)
            ext = ".db.gz.enc" if use_encryption else ".db.gz"
            uploaded_dbs: list[str] = []
            total_stored_bytes = 0
            new_state = dict(state)

            for db_name, raw_bytes, file_stem, schema_ver, has_data in pending:
                raw_sha = _sha256_hex(raw_bytes)
                compressed = gzip.compress(raw_bytes, mtime=0)
                salt_hex = ""
                if use_encryption:
                    payload, salt_hex = _encrypt_bytes(compressed, encrypt_key)
                else:
                    payload = compressed
                stored_sha = _sha256_hex(payload)

                snapshot_key = f"{_db_snapshot_prefix(prefix, db_name)}{file_stem}-{stamp}{ext}"
                latest_key = _db_latest_key(prefix, db_name, use_encryption)

                s3.put_object(snapshot_key, payload)
                s3.put_object(latest_key, payload)

                entry: dict = {
                    "schema_version": schema_ver,
                    "snapshot_key": snapshot_key,
                    "latest_key": latest_key,
                    "raw_sha256": raw_sha,
                    "stored_sha256": stored_sha,
                    "raw_bytes": len(raw_bytes),
                    "stored_bytes": len(payload),
                    "has_data": has_data,
                    "encrypted": use_encryption,
                    "timestamp": now_iso,
                }
                if use_encryption:
                    entry["encryption_salt"] = salt_hex

                remote_dbs[db_name] = entry
                new_state[db_name] = {
                    "raw_sha256": raw_sha,
                    "timestamp": now_iso,
                    "snapshot_key": snapshot_key,
                }
                uploaded_dbs.append(db_name)
                total_stored_bytes += len(payload)

            merged_manifest = {
                "manifest_version": MANIFEST_VERSION,
                "timestamp": now_iso,
                "databases": remote_dbs,
            }
            manifest_bytes = json.dumps(merged_manifest, indent=2, sort_keys=True).encode("utf-8")
            s3.put_object(_manifest_key(prefix), manifest_bytes, content_type="application/json")
            _save_state(resolved_state_dir, new_state)

            for db_name in uploaded_dbs:
                _prune_remote_snapshots(s3, prefix, db_name, config.backup_cloud_keep_count)

        return UploadResult(
            status="ok",
            uploaded_dbs=tuple(uploaded_dbs),
            stored_bytes=total_stored_bytes,
            manifest_timestamp=now_iso,
        )
    finally:
        if temp_persona_dir is not None:
            temp_persona_dir.cleanup()


def _remove_wal_sidecars(db_path: Path) -> None:
    for suffix in ("-wal", "-shm"):
        sidecar = Path(f"{db_path}{suffix}")
        if sidecar.exists():
            try:
                sidecar.unlink()
            except OSError:
                pass


def restore_latest_backup(
    config: BotConfig,
    *,
    db_path: str | Path,
    persona_db_path: str | Path | None = None,
    state_dir: str | Path | None = None,
    force: bool = False,
    only_db: str | None = None,
    snapshot_key: str | None = None,
    timeout: float = 30.0,
    client: httpx.Client | None = None,
) -> RestoreResult:
    """Restore SQLite database(s) atomically from Backblaze B2 with checksum and integrity checks."""
    if not config.has_cloud_backup_config():
        return RestoreResult(status="off")

    main_target = Path(db_path)
    persona_target = Path(persona_db_path) if persona_db_path else None
    resolved_state_dir = Path(state_dir) if state_dir else (main_target.parent / "backups")
    prefix = config.backup_prefix.strip("/") or "juli/backups"

    target_map: dict[str, Path] = {"conversations": main_target}
    if persona_target is not None:
        target_map["persona"] = persona_target

    if only_db is not None:
        if only_db not in target_map:
            raise CloudBackupError(f"Unknown database target {only_db!r}; expected 'conversations' or 'persona'.")
        target_map = {only_db: target_map[only_db]}

    with _make_client(config, timeout=timeout, client=client) as s3:
        manifest = _fetch_manifest(s3, prefix)
        if manifest is None:
            if snapshot_key:
                raise CloudBackupError(
                    f"Cannot restore explicit snapshot {snapshot_key!r}: remote manifest is missing."
                )
            return RestoreResult(status="not_found")

        remote_dbs = manifest.get("databases")
        if not isinstance(remote_dbs, dict) or not remote_dbs:
            raise CloudBackupError("Remote backup manifest contains no databases.")

        # Support explicit snapshot_key restore when only_db is specified.
        to_restore: list[tuple[str, Path, dict]] = []
        for db_name, target in target_map.items():
            entry = remote_dbs.get(db_name)
            if not isinstance(entry, dict):
                continue
            if not force and target.exists() and target.stat().st_size > 0:
                continue
            if snapshot_key and only_db == db_name:
                entry = {**entry, "snapshot_key": snapshot_key, "verify_hashes": False}
            to_restore.append((db_name, target, entry))

        if not to_restore:
            return RestoreResult(
                status="local_exists",
                manifest_timestamp=str(manifest.get("timestamp") or ""),
            )

        staged: list[tuple[str, Path, Path, dict, str, int]] = []
        try:
            # Phase 1: download, verify, decrypt, decompress, and integrity-check ALL DBs before replacing any.
            for db_name, target, entry in to_restore:
                key = str(entry.get("snapshot_key") or "")
                fallback_key = str(entry.get("latest_key") or "")
                verify_hashes = entry.get("verify_hashes", True)

                payload = s3.get_object(key) if key else None
                if payload is None and fallback_key and not (snapshot_key and only_db == db_name):
                    payload = s3.get_object(fallback_key)
                if payload is None:
                    raise CloudBackupError(f"Remote backup object missing for '{db_name}': {key or fallback_key}")

                if verify_hashes:
                    expected_stored = str(entry.get("stored_sha256") or "")
                    if expected_stored and _sha256_hex(payload) != expected_stored:
                        raise CloudBackupError(
                            f"Stored checksum mismatch for '{db_name}' backup ({key})."
                        )

                encrypted = bool(entry.get("encrypted"))
                if encrypted:
                    salt_hex = str(entry.get("encryption_salt") or "")
                    compressed = _decrypt_bytes(payload, config.backup_encryption_key, salt_hex)
                else:
                    compressed = payload

                try:
                    raw_bytes = gzip.decompress(compressed)
                except OSError as exc:
                    raise CloudBackupError(f"Failed to decompress '{db_name}' backup: {exc}") from exc

                if verify_hashes:
                    expected_raw = str(entry.get("raw_sha256") or "")
                    if expected_raw and _sha256_hex(raw_bytes) != expected_raw:
                        raise CloudBackupError(f"Raw checksum mismatch for '{db_name}' backup.")

                target.parent.mkdir(parents=True, exist_ok=True)
                tmp_path = target.with_name(f"{target.name}.restore.tmp")
                tmp_path.write_bytes(raw_bytes)
                verify_sqlite_integrity(tmp_path)
                staged.append((db_name, target, tmp_path, entry, _sha256_hex(raw_bytes), len(raw_bytes)))

            # Phase 2: atomically swap all verified DBs into place and update local state.
            state = _load_state(resolved_state_dir)
            restored_names: list[str] = []
            details: dict[str, dict] = {}
            total_bytes = 0
            main_schema = 0
            manifest_ts = str(manifest.get("timestamp") or "")

            for db_name, target, tmp_path, entry, raw_sha, raw_len in staged:
                _remove_wal_sidecars(target)
                os.replace(tmp_path, target)
                state[db_name] = {
                    "raw_sha256": raw_sha,
                    "timestamp": str(entry.get("timestamp") or manifest_ts),
                    "snapshot_key": str(entry.get("snapshot_key") or ""),
                }
                restored_names.append(db_name)
                total_bytes += raw_len
                if db_name == "conversations":
                    main_schema = int(entry.get("schema_version") or _sqlite_schema_version(target))
                details[db_name] = {
                    "path": str(target),
                    "bytes": raw_len,
                    "schema_version": int(entry.get("schema_version") or 0),
                    "snapshot_key": str(entry.get("snapshot_key") or ""),
                }

            _save_state(resolved_state_dir, state)
            return RestoreResult(
                status="restored",
                restored_dbs=tuple(restored_names),
                manifest_timestamp=manifest_ts,
                schema_version=main_schema,
                restored_bytes=total_bytes,
                details=details,
            )
        except Exception:
            for _db_name, _target, tmp_path, _entry, _sha, _len in staged:
                if tmp_path.exists():
                    try:
                        tmp_path.unlink()
                    except OSError:
                        pass
            # Also clean any temp file currently being written if failed before append.
            for _db_name, target, _entry in to_restore:
                orphan = target.with_name(f"{target.name}.restore.tmp")
                if orphan.exists():
                    try:
                        orphan.unlink()
                    except OSError:
                        pass
            raise


def list_remote_snapshots(
    config: BotConfig,
    *,
    timeout: float = 20.0,
    client: httpx.Client | None = None,
) -> list[dict]:
    """List remote cloud snapshots for conversations and persona DBs, newest first."""
    if not config.has_cloud_backup_config():
        return []
    prefix = config.backup_prefix.strip("/") or "juli/backups"
    results: list[dict] = []
    with _make_client(config, timeout=timeout, client=client) as s3:
        for db_name in ("conversations", "persona"):
            for obj in s3.list_objects(_db_snapshot_prefix(prefix, db_name)):
                results.append({"db": db_name, **obj})
    results.sort(key=lambda o: o["key"], reverse=True)
    return results
