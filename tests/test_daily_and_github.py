from __future__ import annotations

import unittest
from datetime import datetime, timezone
from unittest.mock import MagicMock

from juli.tools.daily_briefs import (
    fetch_on_this_day,
    fetch_today_releases,
    format_on_this_day_text,
    format_releases_text,
)
from juli.tools.github_tool import (
    fetch_recent_major_releases,
    get_github_repo,
    get_latest_release,
    search_github_repos,
)


class DailyBriefsAndGitHubTests(unittest.TestCase):
    def test_fetch_on_this_day_prioritizes_exam_gk_events(self) -> None:
        mock_resp = MagicMock()
        mock_resp.json.return_value = {
            "holidays": [{"text": "Good Governance Day (India)"}],
            "selected": [
                {"year": 1995, "text": "A celebrity bought a hat."},
                {"year": 1903, "text": "First powered flight invented and inaugurated milestone."},
                {"year": 1975, "text": "India launched major space satellite mission."},
            ],
            "events": [],
            "births": [{"year": 1924, "text": "Atal Bihari Vajpayee, Prime Minister of India"}],
        }
        mock_client = MagicMock()
        mock_client.get.return_value = mock_resp

        data = fetch_on_this_day(
            datetime(2026, 12, 25, 8, 0, tzinfo=timezone.utc),
            client=mock_client,
            news_fn=lambda _q, max_results=3: [{"title": "National festival celebrated in India"}],
        )
        self.assertEqual(data["date_label"], "December 25")
        self.assertIn("Good Governance Day (India)", data["holidays"])
        # India/invented exam events should outrank trivial events.
        self.assertIn("India", data["events"][0]["text"] + data["events"][1]["text"])
        card = format_on_this_day_text(data, chat_id=1)
        self.assertIn("Good Governance Day", card)
        self.assertIn("National festival celebrated", card)

    def test_fetch_today_releases_deduplicates_and_caps_at_five(self) -> None:
        gh = [
            {"title": "Alpha v1.0", "source": "GitHub", "url": "https://github.com/a/alpha"},
            {"title": "Beta v2.0", "source": "GitHub", "url": "https://github.com/b/beta"},
        ]
        hn = [
            {"title": "Alpha v1.0", "source": "Hacker News", "url": "https://hn.example/1"},
            {"title": "Gamma v3.0", "source": "Hacker News", "url": "https://hn.example/2"},
            {"title": "Delta Launch", "source": "Hacker News", "url": "https://hn.example/3"},
        ]
        news = [
            {"title": "Epsilon Release", "source": "TechCrunch", "url": "https://tc.example/1"},
            {"title": "Zeta Update", "source": "Verge", "url": "https://verge.example/1"},
        ]
        items = fetch_today_releases(
            max_items=5,
            github_fn=lambda max_items=5, token=None: gh,
            hn_fn=lambda max_items=5: hn,
            news_fn=lambda _q, max_results=5: news,
        )
        self.assertEqual(len(items), 5)
        titles = [i["title"] for i in items]
        self.assertEqual(titles, ["Alpha v1.0", "Beta v2.0", "Gamma v3.0", "Delta Launch", "Epsilon Release"])

        card = format_releases_text(items, date_label="December 26", chat_id=1)
        self.assertIn("Top Releases (max 5)", card)
        self.assertIn("Epsilon Release", card)
        self.assertNotIn("Zeta Update", card)

    def test_github_tool_search_repo_and_releases(self) -> None:
        search_resp = MagicMock()
        search_resp.json.return_value = {
            "items": [
                {
                    "full_name": "The-Pocket/PocketFlow",
                    "description": "Minimal LLM framework",
                    "stargazers_count": 5000,
                    "language": "Python",
                    "html_url": "https://github.com/The-Pocket/PocketFlow",
                    "updated_at": "2026-12-25T12:00:00Z",
                }
            ]
        }
        repo_resp = MagicMock()
        repo_resp.json.return_value = {
            "full_name": "python/cpython",
            "description": "Python",
            "stargazers_count": 65000,
            "forks_count": 30000,
            "open_issues_count": 7000,
            "language": "Python",
            "html_url": "https://github.com/python/cpython",
            "pushed_at": "2026-12-25T10:00:00Z",
        }
        rel_resp = MagicMock(status_code=200)
        rel_resp.json.return_value = {
            "tag_name": "v3.14.0",
            "name": "Python 3.14",
            "published_at": "2026-12-25T20:00:00Z",
            "html_url": "https://github.com/python/cpython/releases/tag/v3.14.0",
            "body": "# Highlights\nFaster interpreter and better errors.",
        }

        client = MagicMock()
        client.get.side_effect = [search_resp, repo_resp, rel_resp, rel_resp]

        found = search_github_repos("pocketflow", client=client)
        self.assertEqual(found[0]["full_name"], "The-Pocket/PocketFlow")

        repo = get_github_repo("python/cpython", client=client)
        self.assertEqual(repo["stars"], 65000)

        rel = get_latest_release("python/cpython", client=client)
        self.assertEqual(rel["tag"], "v3.14.0")

        recent = fetch_recent_major_releases(
            ["python/cpython"],
            within_hours=36,
            client=client,
            now_utc=datetime(2026, 12, 26, 4, 0, tzinfo=timezone.utc),
        )
        self.assertEqual(len(recent), 1)
        self.assertIn("python/cpython v3.14.0", recent[0]["title"])


if __name__ == "__main__":
    unittest.main()
