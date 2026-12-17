"""Small offline regression cases for the candidate policy."""

import json
from pathlib import Path
import runpy
import unittest

policy = runpy.run_path(str(Path(__file__).with_name("check_candidate.py")))
findings = policy["findings"]
check_versions = policy["check_versions"]


class CandidateTest(unittest.TestCase):
    def test_find_renamed_adapter_with_whitespace_changes(self):
        for body in [
            b"normalize_function_schema (" + b"Some(&child))",
            b"normalizeFunctionSchema" + b"(\n child )",
            b"GGML_UNSUPPORTED_OP_MARKERS" + b".every(test)",
            b"const guidance: Record<string, unknown> =" + b"{txt_cfg: request.cfgScale}",
            b"if (policy === 'group')" + b" return ['--offload-to-cpu']",
            b"for (const flag of ['--lora-model-dir'," + b"'--hires-upscalers-dir'])",
            b"You are operating inside " + b"Atomic Chat. Follow the user",
            b"for(const flag of flags){if(skip){" + b"skip=false; continue}}",
        ]:
            with self.subTest(body=body):
                self.assertTrue(list(findings("new/path.ts", body)))

    def test_content_and_paths_have_different_roles(self):
        publisher = b"Un" + b"Sloth"
        self.assertTrue(list(findings("docs/decisions/new.md", publisher)))
        self.assertTrue(list(findings("new.rs", b"studio/" + b"backend/core/inference/old.py")))
        self.assertEqual(list(findings("models.json", publisher + b"/example-GGUF")), [])
        self.assertEqual(list(findings("schema.rs", b"pub fn normalize_function_schema() {}")), [])
        self.assertEqual(list(findings("history.md", b"[Issue #523](../report)")), [])

    def test_conflict_markers(self):
        self.assertTrue(list(findings("README.md", b"<<<<<<< a\nx\n=======\ny\n>>>>>>> b\n")))

    def test_versions(self):
        def fixture(pin):
            return {
                "package.json": json.dumps({"name": "@atomic-chat/core", "version": pin}).encode(),
                "src/version.ts": f"export const CORE_VERSION = '{pin}'".encode(),
            }

        current = fixture("0.26.6")
        self.assertEqual(list(check_versions(current, current)), [])
        self.assertTrue(list(check_versions(fixture("0.26.4"), {})))
        self.assertTrue(list(check_versions(current, fixture("0.27.0"))))
        current["src/version.ts"] = b""
        self.assertTrue(list(check_versions(current, {})))


if __name__ == "__main__":
    unittest.main()
