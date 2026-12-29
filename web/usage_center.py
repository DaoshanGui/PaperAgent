"""Count actual Web provider attempts and reserve budget before sending any bytes."""

from collections import defaultdict
from datetime import date
from decimal import Decimal
from typing import Annotated, Literal
from uuid import uuid4
import json

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field
from pipeline.client import NativeProviderClient

Price = Annotated[Decimal, Field(ge=0, le=1000000, decimal_places=6, allow_inf_nan=False)]
M = Decimal(1000000)


class Policy(BaseModel):
    model_config = ConfigDict(extra="forbid")
    mode: Literal["local", "standard", "economy", "deep"] = "standard"
    daily_calls: int = Field(default=0, ge=0, le=1000000)
    daily_tokens: int = Field(default=0, ge=0, le=10000000000)
    daily_cny: Price = Decimal(0)
    input_rate: Price = Decimal(0)
    output_rate: Price = Decimal(0)
    revision: int = Field(default=0, ge=0)


class LimitReached(ValueError):
    pass


def policy(db, model):
    row = db.execute("SELECT value FROM settings WHERE key='api_policy'").fetchone()
    if not row:
        return Policy()
    data = json.loads(row[0])
    if data.pop("model") != model:
        data.update(input_rate="0", output_rate="0")
    return Policy(**data)


def price(r, actual=True):
    if not r["input_rate"] or not r["output_rate"]:
        return None
    a, b = Decimal(r["input_rate"]), Decimal(r["output_rate"])
    if not (a and b):
        return None
    x, y = (r["input"], r["output"]) if actual else (r["reserve_input"], r["reserve_output"])
    if x is None or y is None:
        return None
    return (a * x + b * y) / M


def receipts(db, day=None):
    where = " WHERE day=?" if day else ""
    yield from db.execute("SELECT * FROM api_calls" + where, (day,) if day else ())
    # Before the ledger, only completed conversations had usage details.
    sql = """SELECT j.id,j.session_id,date(j.created_at,'localtime') day,json_extract(result,'$.usage') usage
           FROM jobs j WHERE j.kind='chat' AND j.status='completed' AND json_valid(result)
           AND NOT EXISTS(SELECT 1 FROM api_calls a WHERE a.job=j.id)"""
    for row in db.execute(
        sql + (" AND date(j.created_at,'localtime')=?" if day else ""), (day,) if day else ()
    ):
        if not row["usage"]:
            continue
        try:
            info = json.loads(row["usage"])
        except (TypeError, ValueError):
            continue
        if not isinstance(info, dict):
            continue
        saved = info.get("calls")
        if not isinstance(saved, list) or not saved:
            saved = [info] if info.get("call_count") else []
        for c in saved:
            if not isinstance(c, dict):
                continue
            yield dict(
                day=row["day"],
                stage=str(c.get("stage") or "历史汇总"),
                model=str(c.get("model") or "未知"),
                job=row["id"],
                session=row["session_id"],
                paper=None,
                status=c.get("status", "completed"),
                input=c.get("input_tokens"),
                output=c.get("output_tokens"),
                input_rate=None,
                output_rate=None,
                reserve_input=c.get("estimated_input_tokens") or 0,
                reserve_output=0,
                count=c.get("call_count") or 1,
            )


def totals(rows):
    summary = dict(
        calls=0,
        failed=0,
        missing=0,
        unpriced=0,
        input=0,
        output=0,
        reserved_tokens=0,
        cost=Decimal(0),
        reserved_cost=Decimal(0),
        reading=0,
    )
    for row in rows:
        count = row["count"] if isinstance(row, dict) else 1
        summary["calls"] += count
        summary["failed"] += int(row["status"] in ("error", "interrupted"))
        summary["reading"] += int(row["stage"] == "ReadingLink")
        if row["input"] is None or row["output"] is None:
            summary["missing"] += count
            summary["reserved_tokens"] += (row["reserve_input"] or 0) + (row["reserve_output"] or 0)
            summary["reserved_cost"] += price(row, False) or 0
        else:
            summary["input"] += row["input"]
            summary["output"] += row["output"]
        if price(row) is None:
            summary["unpriced"] += count
        else:
            summary["cost"] += price(row)
    return summary


def check(db, p, day, reserve=None):
    if p.mode == "local":
        raise LimitReached("仅本地模式已禁止模型调用。")
    if not (p.daily_calls or p.daily_tokens or p.daily_cny):
        return
    used = totals(receipts(db, day))
    if p.daily_calls and used["calls"] >= p.daily_calls:
        raise LimitReached("已达到今日模型请求次数上限。")
    tokens = used["input"] + used["output"] + used["reserved_tokens"]
    if p.daily_tokens and tokens + (sum(reserve) if reserve else 1) > p.daily_tokens:
        raise LimitReached("今日 Token 预算不足，已在发送前停止。")
    if p.daily_cny:
        if not (p.input_rate and p.output_rate):
            raise LimitReached("请配置当前模型单价。")
        available = p.daily_cny - used["cost"] - used["reserved_cost"]
        if available <= 0 or (
            reserve and (p.input_rate * reserve[0] + p.output_rate * reserve[1]) / M > available
        ):
            raise LimitReached("今日费用预算不足，已在发送前停止。")


class Usage:
    def __init__(self, store, model):
        self.store, self.model = store, model
        with store.connect() as db:
            db.execute("UPDATE api_calls SET status='interrupted' WHERE status='pending'")

    def current(self):
        with self.store.connect() as db:
            return policy(db, self.model)

    def admit(self):
        with self.store.connect() as db:
            try:
                check(db, policy(db, self.model), date.today().isoformat())
            except LimitReached as exc:
                raise HTTPException(409, str(exc)) from exc

    def configure(self, config):
        p = self.current()
        runtime = {**config, "meter_provider": True}
        if p.mode == "economy":
            runtime["context_budget_tokens"] = min(
                2048, int(config.get("context_budget_tokens", 4096))
            )
            runtime["max_tokens"] = min(2048, config.get("max_tokens") or 2048)
        elif p.mode == "deep":
            runtime["evidence_strategy"] = "planned"
        return runtime

    def attach(self, client, job=None, session=None, paper=None):
        guard = Meter(self, job, session, paper)
        if isinstance(client, NativeProviderClient):
            client.request_meter = guard
        return guard


class Meter:
    def __init__(self, usage, job, session, paper):
        self.usage, self.job, self.session, self.paper = usage, job, session, paper
        self.denied = None
        self.count = 0

    def begin(self, call, raw_bytes, request):
        try:
            with self.usage.store.connect() as db:
                db.execute("BEGIN IMMEDIATE")
                day = date.today().isoformat()
                p = policy(db, call["model"])
                if p.mode == "economy" and self.count >= 8:
                    raise LimitReached("节省模式单轮最多调用 8 次。")
                config = {**request["config"], "meter_provider": True}
                maximum = config.get("max_tokens") or 8192
                if p.mode == "economy":
                    maximum = min(maximum, 2048)
                if p.daily_tokens or p.daily_cny or p.mode == "economy":
                    config["max_tokens"] = maximum
                request["config"] = config
                # Preflight is deliberately conservative. Only provider usage is reported as actual.
                reserved = (raw_bytes + 256, maximum)
                check(db, p, day, reserved)
                uid = uuid4().hex
                db.execute(
                    "INSERT INTO api_calls VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        uid,
                        day,
                        self.job,
                        self.session,
                        self.paper,
                        call["stage"],
                        call["model"],
                        "pending",
                        None,
                        None,
                        *reserved,
                        str(p.input_rate),
                        str(p.output_rate),
                    ),
                )
                self.count += 1
                return uid
        except LimitReached as exc:
            self.denied = exc
            raise

    def finish(self, uid, call):
        with self.usage.store.connect() as db:
            db.execute(
                "UPDATE api_calls SET status=?,input=?,output=? WHERE id=?",
                (call["status"], call["input_tokens"], call["output_tokens"], uid),
            )


def usage_router(usage):
    router = APIRouter(prefix="/api/usage")

    @router.get("")
    def summary(project: str | None = None):
        today = date.today().isoformat()
        with usage.store.connect() as db:
            db.execute("BEGIN")
            p = policy(db, usage.model)
            sessions = set()
            papers = set()
            if project:
                sessions = {
                    r[0]
                    for r in db.execute(
                        "SELECT resource FROM project_sessions WHERE project=?", (project,)
                    )
                }
                papers = {
                    r[0]
                    for r in db.execute(
                        "SELECT resource FROM project_papers WHERE project=?", (project,)
                    )
                }
            rows = list(receipts(db))
            selected = [
                r for r in rows if not project or r["session"] in sessions or r["paper"] in papers
            ]
            groups = defaultdict(list)
            for r in selected:
                groups[(r["day"], r["model"], r["stage"])].append(r)
            return dict(
                model=usage.model,
                policy=p.model_dump(mode="json"),
                today=totals(r for r in rows if r["day"] == today),
                total=totals(selected),
                groups=[
                    dict(day=d, model=m, stage=s, **totals(group))
                    for (d, m, s), group in sorted(groups.items(), reverse=True)
                ],
            )

    @router.put("")
    def update(body: Policy):
        if body.daily_cny and not (body.input_rate and body.output_rate):
            raise HTTPException(422, "设置金额预算前，请填写两项单价。")
        with usage.store.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if policy(db, usage.model).revision != body.revision:
                raise HTTPException(409, "设置已经变化，请刷新。")
            body.revision += 1
            db.execute(
                "INSERT OR REPLACE INTO settings VALUES('api_policy',?)",
                (json.dumps({**body.model_dump(mode="json"), "model": usage.model}),),
            )
        return body

    return router
