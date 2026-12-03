
import unittest

from collections import Counter

from scripts.itops.sanitize_loghub import (
    sanitize_text,
    sanitize_obj,
    scan_remaining,
    scan_high_risk,
)


class SanitizerTests(unittest.TestCase):

    def test_email_replacement(self):

        text = (
            "builder@example.com"
        )

        result, counts = sanitize_text(text)

        self.assertEqual(
            result,
            "<EMAIL>"
        )

        self.assertEqual(
            counts["email"],
            1
        )

    def test_ipv4_replacement(self):

        text = (
            "authentication failure "
            "from 192.168.1.100"
        )

        result, counts = sanitize_text(text)

        self.assertIn(
            "<IPV4>",
            result
        )

        self.assertEqual(
            counts["ipv4"],
            1
        )

    def test_nested_field_replacement(self):

        record = {
            "raw_log": "from 192.168.1.1",
            "content": "from 192.168.1.1",
            "source_fields": {
                "Content": "from 192.168.1.1"
            }
        }

        result = sanitize_obj(record)

        self.assertEqual(
            result["raw_log"],
            "from <IPV4>"
        )

        self.assertEqual(
            result["content"],
            "from <IPV4>"
        )

        self.assertEqual(
            result["source_fields"]["Content"],
            "from <IPV4>"
        )

    def test_root_guest_preserved(self):

        record = {
            "event_template": (
                "authentication failure; "
                "user=root"
            ),
            "content": "user=guest"
        }

        result = sanitize_obj(record)

        self.assertEqual(
            result["event_template"],
            record["event_template"]
        )

        self.assertEqual(
            result["content"],
            record["content"]
        )

    def test_drain_wildcard_preserved(self):

        text = (
            "image <*> at (<*>): checking"
        )

        result, _ = sanitize_text(text)

        self.assertEqual(
            result,
            text
        )

    def test_no_remaining_email_or_ipv4(self):

        record = {
            "raw_log": (
                "builder@example.com "
                "192.168.1.1"
            )
        }

        result = sanitize_obj(record)

        self.assertEqual(
            scan_remaining(result),
            []
        )

    def test_idempotency(self):

        text = (
            "from 192.168.1.1 "
            "builder@example.com"
        )

        first, _ = sanitize_text(text)

        second, _ = sanitize_text(first)

        self.assertEqual(
            first,
            second
        )

    def test_high_risk_credential_detection(self):

        record = {
            "content": "password=secret123"
        }

        findings = scan_high_risk(record)

        self.assertTrue(
            len(findings) > 0
        )


if __name__ == "__main__":
    unittest.main()
