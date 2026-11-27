# Furiosa NPU 서버

2026-11-26 서버 종료 전 기록. day41(10/30) ~ day57(11/23) 실습이 돌아간 환경

---

## 1. 하드웨어·OS

```
Arch  Device  Firmware            Temp      Power    PCI-BDF
rngd  npu6    2026.4.0, 93d67f3   33.43°C   38.00 W  0000:c3:00.0
```

- NPU 1장(`npu6`), PE 8개
- Ubuntu 22.04.5 LTS / Linux 6.8.0-147-generic x86_64
- 컨테이너로 떠 있었고, 진입 명령이 `furiosa-llm` 설치까지 함

```sh
apt-get update && apt-get install -y openssh-server jq vim screen git \
    libgl1 libglib2.0-0 libsm6 libxext6 libxrender1 gcc-aarch64-linux-gnu \
  && service ssh start \
  && pip install -U 'furiosa-llm==2026.4.0' \
  && tail -f /dev/null
```

`gcc-aarch64-linux-gnu`가 들어 있는 이유는 `.fxb` 빌드에 arm64 크로스 컴파일러가 필요해서 (§5)

---

## 2. 접속

```sh
ssh -p <포트> root@<서버 주소>
```

`~/.ssh/config`에 별칭을 두면 `ssh furiosa-npu`로 줄여 씀

```
Host furiosa-npu
    HostName <서버 주소>
    Port <포트>
    User root
```

작업 폴더는 `/furiosa-study`

---

## 3. conda 환경

| 환경 | 경로 | 비고 |
|---|---|---|
| base | `/root/miniconda3` | `langchain_openai`가 없어 실습 스크립트가 돌지 않음 |
| furiosa | `/root/miniconda3/envs/furiosa` | 실습에 쓰지 않음 |
| furiosa01 | `/root/miniconda3/envs/furiosa01` | 패키지 6개뿐. 실습에 쓰지 않음 |
| furiosa02 | `/root/miniconda3/envs/furiosa02` | 실습용. 모든 스크립트가 이 환경 |

```sh
conda create -n furiosa02 python=3.11 -y
conda activate furiosa02
```

VS Code 실행 버튼은 `/root/miniconda3/envs/furiosa02/bin/python`을 직접 불렀음

---

## 4. 패키지 버전

furiosa02, Python 3.11. 전체 129개 중 실습에 걸린 것

```
furiosa-llm                2026.4.0
furiosa-kernels            2026.4.0
furiosa-smi                2026.4.0
furiosa-tcc                2026.4.0

langchain                  1.5.2
langchain-core             1.8.4
langchain-openai           1.7.4
langgraph                  1.2.24
langgraph-prebuilt         1.1.3
openai                     2.54.0

transformers               5.22.1
numpy                      2.4.6
fastapi                    0.128.0
uvicorn                    0.30.6
```

langchain 1.5.2는 레거시 Agent API(`initialize_agent`·`AgentType`·`AgentExecutor`)가 빠진 버전이고
그 자리를 `langchain.agents.create_agent`가 대신함. 레거시 쪽은 `langchain-classic` 패키지로 떨어져 나갔고
서버에는 설치돼 있지 않았음

---

## 5. serve 명령

진도에 따라 플래그가 하나씩 붙음. 모두 `--devices npu:6 --host 0.0.0.0 --port 8000` 기본 위에 얹는 형태

```sh
# f11 ~ f29 : 기본
furiosa-llm serve furiosa-ai/Qwen3-8B-FP8 \
    --devices npu:6 --host 0.0.0.0 --port 8000

# f30 : 스케줄링 모드 비교
furiosa-llm serve furiosa-ai/Qwen3-8B-FP8 \
    --devices npu:6 --host 0.0.0.0 --port 8000 \
    --enable-overlap-scheduling

# f31 ~ f39 : 도구 호출·Agent
furiosa-llm serve furiosa-ai/Qwen3-4B-FP8 \
    --devices npu:6 --host 0.0.0.0 --port 8000 \
    --enable-overlap-scheduling \
    --enable-auto-tool-choice --tool-call-parser hermes

# 미리 컴파일한 artifact로 띄우기
furiosa-llm serve Qwen/Qwen3-8B-FP8 --fxb ./qwen3-8b-fp8.fxb
```

- `--devices npu:6`의 `6`은 장치 번호(`npu6`)라 서버마다 다름. `furiosa-smi status`로 비어 있는 장치를 확인하고 씀
- 도구 호출 실습의 모델은 `Qwen3-8B-FP8`이 아니라 **`Qwen3-4B-FP8`**
- `--tool-call-parser`는 모델 계열마다 다르고 Qwen3는 `hermes`
- NPU 하나를 serve가 8 PE 통째로 잡으므로 두 모드를 동시에 띄울 수 없음. 안 내리고 다시 띄우면 `EBUSY` (day51 §1 cf\) 참조)

### 상태 확인

```sh
furiosa-smi info          # 장치·펌웨어·온도·전력
furiosa-smi status        # PE 점유와 메모리
watch -n 1 furiosa-smi status
```

### 클라이언트 쪽

```python
client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="EMPTY")
model_id = client.models.list().data[0].id
```

`0.0.0.0`은 서버가 요청을 받는 바인드 주소, `127.0.0.1`은 클라이언트가 붙는 주소

---

## 6. 받아둔 것

서버와 함께 사라지는 것 중 로컬로 옮긴 것

| 항목 | 위치 | 비고 |
|---|---|---|
| 실습 코드 48개 | `furiosa/furiosa1`, `furiosa/furiosa2` | 커밋됨. 서버와 md5 일치 |
| `qwen3-8b-fp8.fxb` | `_save/furiosa/` | 691 MB. `--fxb`로 바로 띄우는 artifact |
| 셸 히스토리 | `_data/bash_history.txt` | §5 serve 명령의 출처 |

`_save/`·`_data/`는 `.gitignore`라 저장소에는 올라가지 않음

HuggingFace 캐시(`/root/.cache/huggingface/hub`)에는 모델 35개가 받아져 있었음. furiosa-ai 변환본 위주로
EXAONE 4.0/4.5, K-EXAONE-236B, Llama-3.1-8B·3.3-70B, Mistral-Nemo, Qwen3(4B~32B),
Qwen3-VL, Qwen3-Embedding·Reranker, Solar-Open-100B. 실습 대상은 `furiosa-ai/Qwen3-8B-FP8`과 `Qwen3-4B-FP8`
