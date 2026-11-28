"""复用采集项目配置的只读 HTTP SQL；不记录地址、鉴权或响应原文。"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd
import yaml


class QuestDBReader:
    def __init__(self, config_path: Path):
        config = {}
        for path in (config_path, config_path.with_name("application-local.yml")):
            if not path.exists():
                if path == config_path:
                    raise FileNotFoundError("未找到 QUESTDB_CONFIG 指定的配置文件")
                continue
            for document in yaml.safe_load_all(path.read_text()):
                if not isinstance(document, dict):
                    continue
                values = document.get("app", {}).get("questdb", {})
                if values:
                    if document.get("spring", {}).get("config", {}).get("activate"):
                        raise ValueError("QuestDB 配置带 profile 条件，请先提供无歧义的有效配置")
                    config.update(values)

        def resolve(value):
            value = str(value)
            for _ in range(10):
                if "${" not in value:
                    return value

                def replacement(match):
                    key, _, default = match.group(1).partition(":")
                    result = os.getenv(key)
                    if result is None and key.startswith("app.questdb."):
                        result = config.get(key.removeprefix("app.questdb."))
                    return str(default if result is None else result)

                value = re.sub(r"\$\{([^{}]+)\}", replacement, value)
            raise ValueError("QuestDB 配置存在未解析的引用")

        self._url = resolve(config["http-url"]).rstrip("/")
        if not self._url.endswith("/exec"):
            self._url += "/exec"
        self._headers = {}
        authorization = resolve(config.get("http-authorization", ""))
        if authorization:
            self._headers["Authorization"] = authorization
        direct = resolve(config.get("direct-connection", True)).lower() == "true"
        self._opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({}) if direct else urllib.request.ProxyHandler()
        )

    def query(self, sql: str, *, max_rows: int = 50000) -> pd.DataFrame:
        # 本模块只接受固定 SELECT。服务端权限仍应设为只读。
        if not sql.lstrip().lower().startswith("select ") or ";" in sql:
            raise ValueError("研究入口只接受单条 SELECT 查询")
        query = urllib.parse.urlencode({"query": sql, "limit": max_rows + 1})
        request = urllib.request.Request(self._url + "?" + query, headers=self._headers)
        try:
            with self._opener.open(request, timeout=30) as response:
                result = json.load(response)
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"QuestDB 只读查询失败，HTTP {exc.code}") from None
        except (urllib.error.URLError, TimeoutError):
            raise RuntimeError("QuestDB 只读查询连接失败或超时；检查配置与直连设置") from None
        if "error" in result or "columns" not in result or "dataset" not in result:
            raise RuntimeError("QuestDB 返回错误或不完整结构，请检查固定 SQL 与数据库版本")
        if len(result["dataset"]) > max_rows:
            raise RuntimeError("查询结果超过显式上限，拒绝把截断结果作为完整数据")
        return pd.DataFrame(result["dataset"], columns=[c["name"] for c in result["columns"]])
