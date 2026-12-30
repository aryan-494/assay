"""Run with python -m unittest discover -s tests/manual -p internal_auth.py."""

import hashlib
import time
import unittest
from uuid import uuid4

import jwt

from evalrag_ai.service.auth import InternalAuthError, verify_internal_token


class InternalAuthTests(unittest.TestCase):
    def setUp(self):
        self.key = b"t" * 48
        self.body = 'लब्धि 🚀'.encode()
        self.now = int(time.time())
        self.data = dict(iss="assay-api", aud="assay-ai", iat=self.now,
                         exp=self.now+60, bh=hashlib.sha256(self.body).hexdigest(),
                         wid=str(uuid4()), uid=str(uuid4()), rid=str(uuid4()))

    def reject(self, token, **kwargs):
        options = {"secret": self.key, "body": self.body, **kwargs}
        with self.assertRaises(InternalAuthError) as error:
            verify_internal_token(token, **options)
        self.assertEqual(str(error.exception), "")

    def test_valid(self):
        result = verify_internal_token(jwt.encode(self.data, self.key),
                                       secret=self.key, body=self.body)
        self.assertEqual(str(result.workspace_id), self.data["wid"])
        self.assertEqual(str(result.user_id), self.data["uid"])
        self.assertEqual(str(result.request_id), self.data["rid"])

    def test_binding(self):
        token = jwt.encode(self.data, self.key)
        self.reject(token, body=self.body+b" ")
        self.reject(token, secret=b"x"*48)
        self.reject(token, secret=b"short")

    def test_required_claims(self):
        for name in self.data:
            with self.subTest(name=name):
                self.reject(jwt.encode({k:v for k,v in self.data.items() if k != name}, self.key))

    def test_claim_types_and_scope(self):
        for change in [dict(wid="bad"), dict(uid=[]), dict(rid=None), dict(bh="0"*64),
                       dict(aud="assay-web"), dict(aud=["assay-ai"]), dict(iss="other"),
                       dict(extra=True), dict(iat=True), dict(exp=float(self.now+50))]:
            with self.subTest(change=change):
                self.reject(jwt.encode(self.data | change, self.key))

    def test_time(self):
        for start, end in [(-80,-20), (60,120), (0,61), (0,0), (0,-1)]:
            self.reject(jwt.encode(self.data | dict(iat=self.now+start, exp=self.now+end), self.key))

    def test_format(self):
        for token in [None, "", "a.b.c", "a"*4097, "a.b", "a...b", "ü.b.c"]:
            self.reject(token)
        self.reject(jwt.encode(self.data, self.key, algorithm="HS384"))
        self.reject(jwt.encode(self.data, self.key, headers={"typ":"other"}))
