#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
mcmem.py — Bộ nhớ thanh ghi M/I/O của bộ điều khiển chuyển động Yaskawa MP3300 ảo.
"""


class MCMemory:
    """Bộ nhớ bit và thanh ghi số nguyên của MP3300 (DI, DO, MB, MW, ML)."""

    def __init__(self):
        self.di = {i: False for i in range(32)}
        self.do = {i: False for i in range(32)}
        self.mb = {}
        self.mw = {}

    def clear(self):
        for k in self.di:
            self.di[k] = False
        for k in self.do:
            self.do[k] = False
        self.mb.clear()
        self.mw.clear()
