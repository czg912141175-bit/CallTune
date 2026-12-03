from pathlib import Path
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "itops"))

import audit_loghub_sensitive as audit


class SensitiveAuditPatternTests(unittest.TestCase):
    def values(self, category, text):
        return [match.group("value") for match in audit.PATTERNS[category].finditer(text)]

    def test_invalid_user_preserves_attack_phrase(self):
        text = "Invalid user webmaster from 192.0.2.17"
        self.assertEqual(self.values("account_identifier", text), ["webmaster"])
        excerpt = audit.redact_excerpt(text)
        self.assertIn("Invalid user", excerpt)
        self.assertNotIn("webmaster", excerpt)

    def test_failed_password_preserves_authentication_semantics(self):
        text = "Failed password for invalid user webmaster from 198.51.100.23"
        self.assertEqual(self.values("account_identifier", text), ["webmaster"])
        excerpt = audit.redact_excerpt(text)
        self.assertIn("Failed password for invalid user", excerpt)

    def test_empty_logname_and_ruser_do_not_consume_next_field(self):
        text = "logname= uid=0 euid=0 tty=ssh ruser= rhost=198.51.100.23 user=root"
        self.assertEqual(self.values("account_identifier", text), ["root"])

    def test_ipv4(self):
        self.assertEqual(self.values("ipv4", "rhost=203.0.113.42"), ["203.0.113.42"])

    def test_email(self):
        self.assertEqual(self.values("email", "contact user@example.com"), ["user@example.com"])

    def test_fqdn_detected_but_apache_filename_not_misclassified(self):
        self.assertEqual(self.values("domain_or_hostname", "host ns.example.com"), ["ns.example.com"])
        self.assertEqual(
            self.values("domain_or_hostname", "workerEnv.init() ok /etc/httpd/conf/workers2.properties"),
            [],
        )

    def test_short_syslog_hostnames(self):
        linux = "Jun 14 15:16:01 combo sshd(pam_unix)[19939]: authentication failure"
        openssh = "Dec 10 06:55:46 LabSZ sshd[24200]: Invalid user webmaster"
        self.assertEqual(self.values("syslog_hostname", linux), ["combo"])
        self.assertEqual(self.values("syslog_hostname", openssh), ["LabSZ"])

    def test_openstack_request_and_opaque_ids(self):
        text = "req-38101a0b-2096-447d-96ea-a692162415ae 113d3a99c3da401fbd62cc2caa5b96d2"
        self.assertEqual(len(self.values("uuid_or_opaque_id", text)), 2)

    def test_private_home_path_but_not_normal_etc_path(self):
        text = "/etc/httpd/conf/workers2.properties /home/alice/.ssh/id_rsa"
        self.assertEqual(self.values("private_path", text), ["/home/alice/.ssh/id_rsa"])

    def test_root_path_boundary(self):
        self.assertEqual(self.values("private_path", "/root/.ssh/id_rsa"), ["/root/.ssh/id_rsa"])
        self.assertEqual(self.values("private_path", "/rooted/path"), [])

    def test_bearer_token_redaction_preserves_header(self):
        text = "Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.abcdefg"
        excerpt = audit.redact_excerpt(text)
        self.assertIn("Authorization: Bearer", excerpt)
        self.assertIn("<BEARER_TOKEN>", excerpt)
        self.assertNotIn("eyJhbGciOiJIUzI1NiJ9", excerpt)

    def test_basic_authorization_is_detected(self):
        text = "Authorization: Basic YWxhZGRpbjpvcGVuc2VzYW1l"
        self.assertEqual(len(self.values("authorization_header", text)), 1)

    def test_credential_assignment_redacts_value_only(self):
        self.assertEqual(
            audit.redact_excerpt("password=supersecret"),
            "password=<CREDENTIAL_ASSIGNMENT>",
        )

    def test_private_key_block_is_removed_from_excerpt(self):
        text = "-----BEGIN OPENSSH PRIVATE KEY-----\nvery-secret-material\n-----END OPENSSH PRIVATE KEY-----"
        excerpt = audit.redact_excerpt(text)
        self.assertEqual(excerpt, "<PRIVATE_KEY_BLOCK>")
        self.assertNotIn("very-secret-material", excerpt)

    def test_existing_placeholder_is_ignored(self):
        self.assertTrue(audit.is_placeholder("<IPV4>"))
        self.assertFalse(audit.is_placeholder("root"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
