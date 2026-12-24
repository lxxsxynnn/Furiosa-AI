# 오픈클로 · 헤르메스를 LangGraph로 묶기

2026-12-24 기준. 상단 오케스트레이터만 LangGraph로 직접 짜고, 에이전트 둘은 각자 돌게 두는 구조를 전제로 정리

---

## 1. 환경

| | 배포판 | 버전 | 실행 파일 |
|---|---|---|---|
| 오픈클로 | `openclaw02` (Ubuntu 24.04) | 2026.12.19 | `~/.npm-global/bin/openclaw` |
| 헤르메스 | `hermes11` | v0.22.4 (2026.9.24) | `~/.local/bin/hermes` |
| LangGraph | 윈도우 | | conda 환경 `langchain` |

- 오픈클로는 Node v24.24.0 위에서 돌고, npm 전역 프리픽스가 `~/.npm-global`이라 PATH 등록이 필요함
- 게이트웨이는 systemd 사용자 서비스로 상주하며 `ws://127.0.0.1:18789`에 바인딩됨
- WSL2 localhost 포워딩이 되므로 윈도우에서 `http://127.0.0.1:18789/`로 바로 닿음
- 오픈클로에 물려 있는 모델은 `openai/gpt-6-astra`라 턴을 돌리면 과금됨

---

## 2. 연결 지점

### 2-1. 오픈클로

| 명령 | 성격 |
|---|---|
| `openclaw agent -m "..." --json` | 에이전트 턴 1회, JSON 출력 |
| `openclaw agent -m "..." --local` | 게이트웨이를 거치지 않고 임베디드로 실행 |
| `openclaw gateway call <method>` | 상주 게이트웨이에 메서드 호출 (RPC) |
| `openclaw gateway auth-token` | 게이트웨이 공유 토큰 확인 |
| `openclaw mcp serve` | 오픈클로 채널을 MCP stdio로 노출 |
| `openclaw mcp probe` | 연결된 MCP 서버의 capability 목록 |
| `openclaw acp` | 게이트웨이 기반 ACP 브리지 |
| `openclaw nodes invoke` | 페어링된 노드 호출 |
| `--channel a2a` | 에이전트 간 채널 |

### 2-2. 헤르메스

| 명령 | 성격 |
|---|---|
| `hermes -z "..."` | 원샷 프롬프트 |
| `hermes -z "..." -m <모델> -t <툴셋>` | 모델·툴셋 지정 |
| `hermes send` | 설정된 플랫폼에 메시지 발송 (스크립트·cron용) |
| `hermes proxy start` | OpenAI 호환 로컬 HTTP 서버 |
| `hermes peer` | 머신 간 봇-투-봇 DM (헤르메스 게이트웨이끼리) |
| `hermes gateway` | 메시징 게이트웨이 |

---

## 3. 묶는 방법

### 3-1. 서브프로세스

LangGraph 노드 안에서 두 CLI를 직접 부름

```python
import json, subprocess

def call_openclaw(message: str) -> str:
    r = subprocess.run(
        ["wsl", "-d", "openclaw02", "--",
         "openclaw", "agent", "-m", message, "--json"],
        capture_output=True, text=True, encoding="utf-8", timeout=300,
    )
    return json.loads(r.stdout)

def call_hermes(message: str) -> str:
    r = subprocess.run(
        ["wsl", "-d", "hermes11", "--", "hermes", "-z", message],
        capture_output=True, text=True, encoding="utf-8", timeout=300,
    )
    return r.stdout.strip()
```

- 설정이 필요 없고 양쪽 에이전트의 도구·메모리·스킬을 그대로 씀
- 턴마다 프로세스를 띄우므로 느리고 스트리밍이 없음
- `wsl` 뒤의 `--`는 그 뒤를 배포판 안 명령으로 넘기라는 구분자

### 3-2. 게이트웨이 RPC

오픈클로만 해당. 상주 게이트웨이에 WebSocket으로 붙어 세션을 유지함

```bash
openclaw gateway auth-token          # 토큰 확인
openclaw gateway call <method>       # 메서드 호출
openclaw gateway probe               # 도달성·인증 확인
```

- 3-1보다 빠르고 세션이 이어짐
- 부를 수 있는 메서드 목록을 먼저 확인해야 함
- 게이트웨이가 loopback 바인딩이라 같은 머신에서만 붙음

### 3-3. MCP로 툴화

MCP 서버의 도구를 LangChain 도구로 바꾸면 `bind_tools` → `ToolNode` 구조에 그대로 꽂힘 (day33 §3)

```bash
openclaw mcp serve      # 오픈클로 채널을 MCP stdio로 노출
openclaw mcp probe      # 실제로 나오는 capability 확인
```

- `mcp serve`는 설명이 "채널을 노출"이라 에이전트 턴이 아니라 메시징 채널만 나올 수 있음. `probe`로 먼저 확인할 것
- 헤르메스도 MCP 서버를 소비하므로 (`hermes security`가 MCP 서버까지 감사함) 방향을 뒤집어 붙일 수도 있음
- LangChain 쪽 MCP 어댑터 패키지 이름과 API는 버전마다 달라서 설치 시점에 확인 필요

### 3-4. 헤르메스를 모델처럼

```bash
hermes proxy start
hermes proxy status      # 어떤 upstream이 준비됐는지
```

```python
ChatOpenAI(base_url="http://127.0.0.1:<포트>/v1", api_key="아무거나")
```

- 프록시가 자격증명을 붙여 주므로 bearer 토큰은 아무 값이나 됨
- **이 프록시는 프로바이더로 가는 통로지 헤르메스 에이전트가 아님.** 모델만 빌려 쓰는 것이라 헤르메스의 도구·스킬은 거치지 않음
- 에이전트 둘을 연결한다는 취지와는 어긋나므로, 모델이 필요할 때만 씀

---

## 4. 상단 그래프 구조

```
                START
                  │
         ┌────────┴────────┐        fan-out (day34 §3)
   openclaw 노드      hermes 노드
         └────────┬────────┘        fan-in
            결과 통합 노드            (day35 §1)
                  │
                 END
```

```python
from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

class State(TypedDict):
    messages: Annotated[list, add_messages]
    openclaw: str      # 노드마다 키를 따로 둠
    hermes: str

def node_openclaw(state: State):
    return {"openclaw": call_openclaw(state["messages"][-1].content)}

def node_hermes(state: State):
    return {"hermes": call_hermes(state["messages"][-1].content)}

def node_merge(state: State):
    ...     # 앞 결과를 프롬프트에 넣어 LLM이 최종 답을 씀

builder = StateGraph(State)
builder.add_node("openclaw", node_openclaw)
builder.add_node("hermes", node_hermes)
builder.add_node("merge", node_merge)

builder.add_edge(START, "openclaw")
builder.add_edge(START, "hermes")       # 같은 단계에서 둘 다 실행
builder.add_edge("openclaw", "merge")
builder.add_edge("hermes", "merge")     # 둘을 한 노드로 모음
builder.add_edge("merge", END)

graph = builder.compile()
```

- 두 노드가 같은 단계에서 리듀서 없는 같은 키를 바꾸면 `InvalidUpdateError`가 남. 키를 따로 두거나 `add_messages`를 걺 (day34 §3 cf))
- 통합 노드는 이어 붙이는 대신 앞 결과를 프롬프트에 넣어 LLM이 최종 답을 쓰게 함. 결과마다 이름을 붙이고 우선순위를 지시 (day35 §1)
- 나눠 보내는 방식으로 가려면 fan-out 대신 `add_conditional_edges`로 어느 에이전트에 보낼지 고름 (day33 §3)
- 대화를 이어가려면 `compile(checkpointer=InMemorySaver())`에 같은 `thread_id` (day34 §2)

---

## 5. 작업 순서

1. 3-1로 양쪽이 불리는지 확인. 설정 없이 바로 됨
2. 느리면 오픈클로만 3-2로 교체
3. 도구 단위로 쓰고 싶으면 `openclaw mcp probe`로 3-3이 쓸만한지 확인

세 방법 모두 4장의 그래프 코드는 그대로 두고 노드 함수 안만 바뀜

---

## 6. 확인하지 못한 것

- `openclaw gateway call`로 부를 수 있는 메서드 목록
- `openclaw mcp serve`가 실제로 노출하는 capability
- `hermes proxy`의 기본 포트
- `a2a` 채널과 `hermes peer`로 LangGraph 없이 둘을 직접 붙이는 방법
