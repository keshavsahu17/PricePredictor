"""HTTP contract tests for the local demonstration app (no browser required)."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from app import MAX_BODY_BYTES, create_server


class FakePredictor:
    """Deterministic fake: these tests exercise HTTP boundaries, not regression."""

    metadata = {
        "reference_year": 2020,
        "methods": [{"id": "normal_equation", "label": "Normal Equation"}, {"id": "gradient_descent", "label": "Gradient descent"}],
        "fields": [{"name": "year", "label": "Year", "type": "integer", "default": 2015}, {"name": "km_driven", "label": "Kilometres", "type": "number", "default": 50000}],
    }

    def predict(self, payload, method="normal_equation"):
        if method not in {"normal_equation", "gradient_descent"}:
            raise ValueError("Unknown training method.")
        if set(payload) != {"year", "km_driven"}:
            raise ValueError("Both vehicle details are required.")
        if not isinstance(payload["year"], (int, float)) or payload["year"] > 2020:
            raise ValueError("Year must not exceed 2020.")
        return {"prediction_inr": 250000.0, "prediction_lakh": 2.5, "method": method, "inputs": payload, "contributions": [], "warnings": [], "reference_year": 2020}

    def coefficient_table(self, method="normal_equation"):
        return [{"label": "Intercept", "coefficient_inr": 250000.0, "explanation": "Test value."}]


class AppHTTPTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.results = Path(cls.tmp.name)
        (cls.results / "metrics.json").write_text(json.dumps({"dataset": {"train_rows": 80, "test_rows": 20}, "models": {}}), encoding="utf-8")
        (cls.results / "figures").mkdir()
        (cls.results / "figures" / "plot.png").write_bytes(b"\x89PNG\r\n\x1a\n")
        (cls.results / "model_bundle.json").write_text('{"private_to_server":true}', encoding="utf-8")
        cls.server = create_server(port=0, predictor=FakePredictor(), results_dir=cls.results, quiet=True)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=3)
        cls.tmp.cleanup()

    def request(self, path, payload=None, *, raw=None, content_type="application/json"):
        data = raw if raw is not None else json.dumps(payload).encode("utf-8") if payload is not None else None
        req = Request(self.base + path, data=data, headers={"Content-Type": content_type} if data is not None else {})
        try:
            response = urlopen(req, timeout=5)
        except HTTPError as error:
            response = error
        with response:
            return response.status, response.headers, response.read()

    def test_home_and_assets_are_served_with_browser_security_headers(self):
        for path, content in [("/", b"Auto Estimate"), ("/static/app.js", b"initialise"), ("/static/styles.css", b"--ink")]:
            with self.subTest(path=path):
                status, headers, body = self.request(path)
                self.assertEqual(status, 200)
                self.assertIn(content, body)
                self.assertEqual(headers["X-Content-Type-Options"], "nosniff")
                self.assertIn("frame-ancestors 'none'", headers["Content-Security-Policy"])

    def test_metadata_and_report_use_actual_predictor_and_results(self):
        status, _, body = self.request("/api/meta")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["reference_year"], 2020)
        status, _, body = self.request("/api/results")
        report = json.loads(body)
        self.assertEqual(status, 200)
        self.assertEqual(report["metrics"]["dataset"]["train_rows"], 80)
        self.assertEqual(report["figures"], ["plot.png"])
        self.assertIn("gradient_descent", report["coefficients"])

    def test_prediction_passes_selected_method_and_returns_raw_value(self):
        for method in ("normal_equation", "gradient_descent"):
            with self.subTest(method=method):
                status, _, body = self.request("/api/predict", {"year": 2015, "km_driven": 50000, "method": method})
                result = json.loads(body)
                self.assertEqual(status, 200)
                self.assertEqual(result["method"], method)
                self.assertEqual(result["prediction_inr"], 250000)

    def test_invalid_inputs_return_actionable_error(self):
        cases = [
            {"year": 2024, "km_driven": 50000},
            {"year": 2015},
            {"year": 2015, "km_driven": 50000, "method": "not_a_method"},
            {"year": 2015, "km_driven": 50000, "method": []},
            {"year": 2015, "km_driven": 50000, "extra": "unexpected"},
            [2015, 50000],
        ]
        for payload in cases:
            with self.subTest(payload=payload):
                status, _, body = self.request("/api/predict", payload)
                self.assertEqual(status, 400)
                self.assertTrue(json.loads(body)["error"])

    def test_malformed_or_nonfinite_json_is_rejected(self):
        for raw in (b"not json", b'{"year":NaN,"km_driven":50000}', b'{"year":Infinity,"km_driven":50000}', b"\xff"):
            with self.subTest(raw=raw):
                status, _, _ = self.request("/api/predict", raw=raw)
                self.assertEqual(status, 400)

    def test_wrong_content_type_and_oversize_body_are_rejected(self):
        status, _, _ = self.request("/api/predict", raw=b"year=2015", content_type="text/plain")
        self.assertEqual(status, 415)
        status, _, _ = self.request("/api/predict", raw=b" " * (MAX_BODY_BYTES + 1))
        self.assertEqual(status, 413)

    def test_file_serving_cannot_escape_the_whitelist(self):
        for path in ("/app.py", "/results/model_bundle.json", "/static/../app.py", "/figures/../model_bundle.json", "/figures/%2e%2e%2fmodel_bundle.json", "/figures/unknown.png"):
            with self.subTest(path=path):
                status, _, body = self.request(path)
                self.assertEqual(status, 404)
                self.assertNotIn(b"private_to_server", body)
        status, headers, _ = self.request("/figures/plot.png")
        self.assertEqual(status, 200)
        self.assertEqual(headers["Content-Type"], "image/png")

    def test_unknown_post_endpoint_is_rejected(self):
        status, _, _ = self.request("/api/other", {"year": 2015})
        self.assertEqual(status, 404)


if __name__ == "__main__":
    unittest.main()
