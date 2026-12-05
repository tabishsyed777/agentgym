"""Baseline policies: RandomPolicy and observation-only HeuristicPolicy."""

from __future__ import annotations

import json
import re
from typing import Any

from agentgym.agents.base import PolicyResponse, PolicyTurn
from agentgym.core.seeding import make_rng


def _tool_json(tool: str, **args: Any) -> str:
    return json.dumps({"tool": tool, "args": args})


class RandomPolicy:
    """Uniformly samples syntactically valid tool calls from the task's tool specs."""

    def __init__(self, *, seed: int = 0) -> None:
        self.base_seed = seed
        self.name = "random"
        self._rng = make_rng(seed, "random_policy")
        self._tools: list[dict[str, Any]] = []
        self._public_meta: dict[str, Any] = {}
        self._max_steps = 10

    def reset(self, task_info: dict[str, Any], initial_obs: str) -> None:
        _ = initial_obs
        task_seed = int(task_info.get("seed", self.base_seed))
        self._rng = make_rng(self.base_seed, task_seed, str(task_info.get("task_id", "")))
        self._tools = list(task_info.get("tools", []))
        self._public_meta = dict(task_info.get("public_metadata", {}))
        self._max_steps = int(task_info.get("max_steps", 10))

    async def act(self, observation: str, history: list[PolicyTurn]) -> PolicyResponse:
        non_submit = [t for t in self._tools if t["name"] not in ("submit", "submit_answer")]
        submit_tools = [t for t in self._tools if t["name"] in ("submit", "submit_answer")]

        if submit_tools and (
            len(history) >= self._max_steps - 1 or (non_submit and self._rng.random() < 0.12)
        ):
            chosen = submit_tools[0]
        elif non_submit:
            chosen = self._rng.choice(non_submit)
        else:
            chosen = self._rng.choice(self._tools)

        tname = str(chosen["name"])
        args: dict[str, Any] = {}
        if tname in ("read_file", "write_file"):
            files = self._public_meta.get("source_files") or ["app.py"]
            args["path"] = self._rng.choice(list(files))
            if tname == "write_file":
                args["content"] = "# random edit\n"
        elif tname == "run_shell":
            args["command"] = "ls"
        elif tname == "run_sql":
            args["query"] = "SELECT name FROM sqlite_master WHERE type='table';"
        elif tname == "run_python":
            args["code"] = "print(0)"
        elif tname == "submit_answer":
            args["answer"] = 0
        elif tname in ("click", "type", "select"):
            ids = re.findall(r"\[id=(\d+)\]", observation)
            el_id = int(self._rng.choice(ids)) if ids else 1
            args["id"] = el_id
            if tname == "type":
                args["text"] = "test"
            elif tname == "select":
                args["option"] = "yes"
        elif tname == "scroll":
            args["direction"] = self._rng.choice(["up", "down"])
        elif tname == "goto":
            args["url"] = str(self._public_meta.get("start_path", "/"))

        return PolicyResponse(action_str=_tool_json(tname, **args))


class HeuristicPolicy:
    """Observation-only scripted baseline for CodeFixEnv, ToolUseEnv, and WebEnv."""

    def __init__(self) -> None:
        self.name = "heuristic"
        self._env_name = ""
        self._prompt = ""
        self._meta: dict[str, Any] = {}
        self._max_steps = 10
        self._stage = 0
        self._files_to_read: list[str] = []
        self._last_read_path: str | None = None
        self._last_sql_rows: list[Any] | None = None
        self._web_queue: list[str] = []

    def reset(self, task_info: dict[str, Any], initial_obs: str) -> None:
        self._env_name = str(task_info.get("env_name", ""))
        self._prompt = str(task_info.get("prompt", initial_obs))
        self._meta = dict(task_info.get("public_metadata", {}))
        self._max_steps = int(task_info.get("max_steps", 10))
        self._stage = 0
        self._files_to_read = list(self._meta.get("source_files", []))
        self._last_read_path = None
        self._last_sql_rows = None
        self._web_queue = []

    async def act(self, observation: str, history: list[PolicyTurn]) -> PolicyResponse:
        if self._env_name == "codefix":
            return PolicyResponse(action_str=self._act_codefix(observation, history))
        if self._env_name == "tooluse":
            return PolicyResponse(action_str=self._act_tooluse(observation, history))
        if self._env_name == "web":
            return PolicyResponse(action_str=self._act_web(observation, history))
        return PolicyResponse(action_str=_tool_json("submit"))

    # --- CodeFix generic static-analysis heuristic ---
    def _act_codefix(self, observation: str, history: list[PolicyTurn]) -> str:
        if len(history) >= self._max_steps - 1:
            return _tool_json("submit")

        if self._stage == 0:
            self._stage = 1
            return _tool_json("run_tests")

        if self._last_read_path is not None and f"=== {self._last_read_path} ===" in observation:
            path = self._last_read_path
            self._last_read_path = None
            content = observation.split(f"=== {path} ===\n", 1)[1].rsplit("\n\n[Step", 1)[0]
            patched = self._apply_generic_codefix_rules(content)
            if patched != content:
                return _tool_json("write_file", path=path, content=patched)

        if self._files_to_read:
            next_file = self._files_to_read.pop(0)
            self._last_read_path = next_file
            return _tool_json("read_file", path=next_file)

        return _tool_json("submit")

    @staticmethod
    def _apply_generic_codefix_rules(src: str) -> str:
        # Generic lint/bug-pattern fixes only (mutable defaults -> None)
        out = re.sub(
            r"(\w+:\s*list\[[^\]]+\])\s*=\s*\[\]",
            r"\1 | None = None",
            src,
        )
        out = re.sub(
            r"(\w+:\s*dict\[[^\]]+\])\s*=\s*\{\}",
            r"\1 | None = None",
            out,
        )
        return out

    # --- ToolUse simple SQL / Python heuristic ---
    def _act_tooluse(self, observation: str, history: list[PolicyTurn]) -> str:
        family = self._meta.get("family", "sql")
        if family == "sql":
            if self._stage == 0:
                self._stage = 1
                tables = re.findall(r"-\s+([a-zA-Z_]\w*)\(", self._prompt)
                cols = self._meta.get("expected_columns", ["*"])
                tbl = tables[0] if tables else "sqlite_master"
                col_sql = ", ".join(cols) if tbl != "sqlite_master" else "name"
                return _tool_json("run_sql", query=f"SELECT {col_sql} FROM {tbl} LIMIT 25;")

            if self._stage == 1:
                self._stage = 2
                json_part = observation.rsplit("\n\n[Step", 1)[0]
                try:
                    payload = json.loads(json_part)
                    rows = payload.get("rows", [])
                    return _tool_json("submit_answer", answer=rows)
                except json.JSONDecodeError:
                    return _tool_json("submit_answer", answer=[])

            return _tool_json("submit_answer", answer=[])

        # Math family: attempt simple file inspection or fallback submit
        if self._stage == 0:
            self._stage = 1
            data_files = self._meta.get("data_files", [])
            if data_files:
                fname = data_files[0]
                return _tool_json(
                    "run_python",
                    code=f"print(open({fname!r}).read()[:400])",
                )
            nums = re.findall(r"[-+]?\d*\.?\d+", self._prompt)
            guess = float(nums[-1]) if nums else 0.0
            return _tool_json("submit_answer", answer=guess)
        return _tool_json("submit_answer", answer=0.0)

    # --- WebEnv DOM-parsing heuristic ---
    def _act_web(self, observation: str, history: list[PolicyTurn]) -> str:
        if len(history) >= self._max_steps - 1:
            return _tool_json("submit")

        if self._web_queue:
            return self._web_queue.pop(0)

        # Always dismiss blocking popup overlay first
        if "[POPUP OVERLAY ACTIVE" in observation:
            m = re.search(r'\[id=(\d+)\]\s+button\s+"Close Popup"', observation)
            if m:
                return _tool_json("click", id=int(m.group(1)))

        site = self._meta.get("site_type", "")
        if site == "travel":
            return self._act_web_travel(observation)
        if site == "store":
            return self._act_web_store(observation)
        if site == "portal":
            return self._act_web_portal(observation)
        return _tool_json("submit")

    @staticmethod
    def _dom_id(obs: str, pattern: str) -> int | None:
        m = re.search(rf"\[id=(\d+)\]\s+{pattern}", obs)
        return int(m.group(1)) if m else None

    def _act_web_travel(self, obs: str) -> str:
        if "Booking Confirmed" in obs:
            return _tool_json("submit")

        # Search page
        if "SkyHop Flight Search" in obs:
            m = re.search(
                r"from `([^`]+)` to `([^`]+)` on `([^`]+)` for passenger `([^`]+)`",
                self._prompt,
            )
            if m:
                origin, dest, date, _ = m.groups()
                for name, val in [("origin", origin), ("dest", dest), ("date", date)]:
                    eid = self._dom_id(obs, rf'select\[name="{name}"\]')
                    if eid is not None:
                        self._web_queue.append(_tool_json("select", id=eid, option=val))
                btn = self._dom_id(obs, r'button "Search Flights"')
                if btn is not None:
                    self._web_queue.append(_tool_json("click", id=btn))
                if self._web_queue:
                    return self._web_queue.pop(0)

        # Results page: compare total cost = base + (bag if needed else 0)
        if "Flights:" in obs:
            need_bag = "with a checked bag" in self._prompt
            cards = re.findall(
                r"(FL\d+-[\w-]+).*?Base Fare: \$(\d+)\s*\|\s*Checked Bag Fee: \$(\d+).*?\[id=(\d+)\]\s+link \"Select Flight",
                obs,
                re.DOTALL,
            )
            if cards:
                best = min(
                    cards,
                    key=lambda c: int(c[1]) + (int(c[2]) if need_bag else 0),
                )
                return _tool_json("click", id=int(best[3]))

        # Checkout page
        if "Flight Checkout" in obs or "Checkout:" in obs:
            m = re.search(r"for passenger `([^`]+)`", self._prompt)
            passenger = m.group(1) if m else "Guest"
            bag_opt = "yes" if "with a checked bag" in self._prompt else "no"
            seat = "premium" if "`premium`" in self._prompt else "economy"

            p_id = self._dom_id(obs, r'input\[type="text", name="passenger_name"\]')
            b_id = self._dom_id(obs, r'select\[name="checked_bag"\]')
            s_id = self._dom_id(obs, r'select\[name="seat_class"\]')
            go_id = self._dom_id(obs, r'button "Complete Booking"')
            if p_id is not None:
                self._web_queue.append(_tool_json("type", id=p_id, text=passenger))
            if b_id is not None:
                self._web_queue.append(_tool_json("select", id=b_id, option=bag_opt))
            if s_id is not None:
                self._web_queue.append(_tool_json("select", id=s_id, option=seat))
            if go_id is not None:
                self._web_queue.append(_tool_json("click", id=go_id))
            if self._web_queue:
                return self._web_queue.pop(0)

        return _tool_json("submit")

    def _act_web_store(self, obs: str) -> str:
        if "Order Confirmed" in obs:
            return _tool_json("submit")

        if "ByteMart Catalog" in obs:
            m = re.search(
                r"add (\d+)x `([^`]+)` in variant `([^`]+)`",
                self._prompt,
            )
            if m:
                qty, prod_name, variant = m.groups()
                # Filter by product name first if multiple cards are shown
                q_id = self._dom_id(obs, r'input\[type="text", name="q"\]')
                f_id = self._dom_id(obs, r'button "Filter"')
                add_id = self._dom_id(obs, rf'button "Add {re.escape(prod_name)}"')
                # Check how many Add buttons exist; if >1, filter first so var/qty ids belong to target
                all_adds = re.findall(r'button "Add ', obs)
                if len(all_adds) > 1 and q_id is not None and f_id is not None:
                    self._web_queue.append(_tool_json("type", id=q_id, text=prod_name))
                    self._web_queue.append(_tool_json("click", id=f_id))
                    return self._web_queue.pop(0)

                if add_id is not None:
                    v_id = self._dom_id(obs, r'select\[name="variant"\]')
                    qty_id = self._dom_id(obs, r'input\[type="number", name="qty"\]')
                    if v_id is not None:
                        self._web_queue.append(_tool_json("select", id=v_id, option=variant))
                    if qty_id is not None:
                        self._web_queue.append(_tool_json("type", id=qty_id, text=qty))
                    self._web_queue.append(_tool_json("click", id=add_id))
                    return self._web_queue.pop(0)

        if "Shopping Cart" in obs:
            m_ship = re.search(r"shipping to `([^`]+)` at `([^`]+)`", self._prompt)
            m_promo = re.search(r"promo code `([^`]+)`", self._prompt)
            if m_ship:
                ship_name, ship_addr = m_ship.groups()
                n_id = self._dom_id(obs, r'input\[type="text", name="shipping_name"\]')
                a_id = self._dom_id(obs, r'input\[type="text", name="shipping_address"\]')
                p_id = self._dom_id(obs, r'input\[type="text", name="promo_code"\]')
                go_id = self._dom_id(obs, r'button "Place Order"')
                if n_id is not None:
                    self._web_queue.append(_tool_json("type", id=n_id, text=ship_name))
                if a_id is not None:
                    self._web_queue.append(_tool_json("type", id=a_id, text=ship_addr))
                if m_promo and p_id is not None:
                    self._web_queue.append(_tool_json("type", id=p_id, text=m_promo.group(1)))
                if go_id is not None:
                    self._web_queue.append(_tool_json("click", id=go_id))
                if self._web_queue:
                    return self._web_queue.pop(0)

        return _tool_json("submit")

    def _act_web_portal(self, obs: str) -> str:
        if "Application Submitted" in obs:
            return _tool_json("submit")

        def _field(label: str) -> str:
            m = re.search(rf"- {re.escape(label)}: `([^`]+)`", self._prompt)
            return m.group(1) if m else ""

        if "Step 1 of 2" in obs:
            specs = [
                (r'input\[type="text", name="applicant_name"\]', "type", _field("Applicant Name")),
                (r'input\[type="email", name="email"\]', "type", _field("Email")),
                (r'select\[name="department"\]', "select", _field("Department")),
                (r'select\[name="request_type"\]', "select", _field("Request Type")),
            ]
            for pat, tool, val in specs:
                eid = self._dom_id(obs, pat)
                if eid is not None and val:
                    key = "text" if tool == "type" else "option"
                    self._web_queue.append(_tool_json(tool, id=eid, **{key: val}))
            nxt = self._dom_id(obs, r'button "Next Step"')
            if nxt is not None:
                self._web_queue.append(_tool_json("click", id=nxt))
            if self._web_queue:
                return self._web_queue.pop(0)

        if "Step 2 of 2" in obs:
            specs2 = [
                (r'input\[type="text", name="project_title"\]', "type", _field("Project Title")),
                (r'input\[type="number", name="budget_usd"\]', "type", _field("Budget (USD)")),
                (r'select\[name="priority"\]', "select", _field("Priority")),
                (r'select\[name="agree_terms"\]', "select", "yes"),
            ]
            for pat, tool, val in specs2:
                eid = self._dom_id(obs, pat)
                if eid is not None and val:
                    key = "text" if tool == "type" else "option"
                    self._web_queue.append(_tool_json(tool, id=eid, **{key: val}))
            sub = self._dom_id(obs, r'button "Submit Application"')
            if sub is not None:
                self._web_queue.append(_tool_json("click", id=sub))
            if self._web_queue:
                return self._web_queue.pop(0)

        return _tool_json("submit")
