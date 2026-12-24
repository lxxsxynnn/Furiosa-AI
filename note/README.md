# 스터디 노트

Keras 딥러닝 학습 노트. 날짜별 노트북 한 개 + 그날 실습한 스크립트로 구성됩니다.

| 노트 | 날짜 | 다룬 내용 | 실습 코드 |
|---|---|---|---|
| [day01](day01_0831_keras.ipynb) | 08/31 | 환경 구축, AI 수학 기초, 순전파/역전파, Sequential·Dense, epoch/batch_size | `keras/keras01.py` ~ `keras06_batch.py` |
| [day02](day02_0901_keras.ipynb) | 09/01 | 파이썬 import 방식, 스칼라~텐서, shape, reshape, train/test 분리 | `keras/keras07_matrix.py` ~ `keras09_train_test1.py` |
| [day03](day03_0902_keras.ipynb) | 09/02 | 학습과 추론(NPU), train/test 분리, 시각화, 실전 데이터셋, loss 읽는 법 (작성 중) | `keras/keras09_train_test2.py` ~ `keras11_03_boston_tf.py` |
| [day04](day04_0903_keras.ipynb) | 09/03 | 회귀와 분류, MSE/MAE/RMSE, R², evaluate와 predict, pandas·CSV, 이상치·결측치, 대회 데이터 구조 | `keras/keras12_01_RS_RMSE_boston.py` ~ `keras13_ddarung01.py` |
| [day05](day05_0904_keras.ipynb) | 09/04 | 문자열·경로 다루기, 판다스 기초, 제출 파이프라인, 데이터 누수, 활성화 함수와 ReLU | `keras/keras13_ddarung02_submit.py` ~ `keras14_kaggle_bike1.py` |
| [day06](day06_0907_keras.ipynb) | 09/07 | 딕셔너리, verbose, 검증 데이터(validation), 학습 시간 측정, history 시각화, EarlyStopping | `keras/keras15_verbose.py` ~ `keras20_EarlyStopping5_kaggle_bike.py` |
| [day07](day07_0908_keras.ipynb) | 09/08 | 속성·키 접근, local/global minima, 회귀에서 분류로, stratify, sigmoid, binary_crossentropy와 metrics | `keras/keras21_sigmoid_metrics_cancer.py` |
| [day08](day08_0909_keras.ipynb) | 09/09 | 클래스 인스턴스화·메서드 체이닝, 다중분류, 원핫 인코딩, softmax, argmax | `keras/keras23_softmax1_OneHot_iris.py` ~ `keras23_softmax4_digits.py` |
| [day09](day09_0910_keras.ipynb) | 09/10 | 판다스→넘파이, 이진을 다중으로 풀기, `summary()`와 파라미터 개수, `input_shape`, 스케일링과 그 순서 | `keras/keras24_kaggle_santander.py` ~ `keras28_Scaler10_digits.py` |
| [day10](day10_0911_keras.ipynb) | 09/11 | 스케일링의 목적, 스케일러 4종(MinMax·Standard·MaxAbs·Robust)과 이상치, 모델 저장·불러오기 | `keras/keras29_1_save_model.py` ~ `keras29_4_load_model2.py` |
| [day11](day11_0914_keras.ipynb) | 09/14 | 파일명 문자열 만들기, 가중치 저장·불러오기, ModelCheckpoint, 체크포인트 이력 남기기, Dropout, 함수형 모델 | `keras/keras29_5_save_weights.py` ~ `keras34_function00.py` |
| [day12](day12_0915_keras.ipynb) | 09/15 | GPU 환경 구축(TF 2.9 버전 조합), CPU·GPU 실행 시간 비교, 모델 종류와 데이터 차원, CNN(이미지 수치화, `Conv2D`, MNIST, 이미지 스케일링) | `keras/keras35_gpu_test00.py` ~ `keras36_cnn3_mnist.py` |
| [day13](day13_0916_keras.ipynb) | 09/16 | `Flatten`, `Conv2D`의 filters 인자, padding, strides, MaxPooling | `keras/keras36_cnn1.py` ~ `keras39_MaxPooling_0.py` |
| [day14](day14_0917_keras.ipynb) | 09/17 | Conv2D 파라미터 개수 계산, Global Average Pooling, DNN으로 이미지 처리, 2차원 데이터를 CNN으로 처리 | `keras/keras39_MaxPooling0.py` ~ `keras42_cnn10_digits.py` |
| [day15](day15_0918_keras.ipynb) | 09/18 | ImageDataGenerator와 증폭, fill_mode, 폴더 구조로 x·y 만들기, batch_size와 Iterator, 제너레이터를 모델에 먹이는 법 | `keras/keras44_ImageDataGenerator1.py` ~ `keras44_ImageDataGenerator3_CatDog.py` |
| [day16](day16_0921_keras.ipynb) | 09/21 | train/test 분리가 없는 데이터, `class_mode`, 출력층과 loss의 짝, 타입별 인덱싱, 이미지 한 장으로 예측, `flow`로 증폭 | `keras/keras46_01_save_npy_horse.py` ~ `keras50_flow1.py` |
| [day17](day17_0922_keras.ipynb) | 09/22 | 증폭으로 훈련셋 늘리기, `randint`와 `choice`, 검증셋을 증폭 전에 나누는 이유, 데이터셋마다 다른 x·y 형태 | `keras/keras50_flow2_next.py` ~ `keras51_augment4_cifar100.py` |
| [day18](day18_0923_keras.ipynb) | 09/23 | `learning_rate` 직접 지정, `ReduceLROnPlateau`, RNN 도입(순환·timesteps·입력 차원) | `keras/keras52_optimizer01_california.py` ~ `keras53_ReduceLR15_man_woman.py` |
| [day19](day19_0928_keras.ipynb) | 09/28 | `split_x`로 수열 자르기, 콤마 인덱싱 | `keras/keras55_LSTM2_scale.py` ~ `keras56_split1.py` |
| [day20](day20_0929_keras.ipynb) | 09/29 | 모델별 입력·출력 차원, `return_sequences`와 RNN 쌓기, 가중치 초기화 난수, `drop`, 예측 시점과 데이터 누수 | `keras/keras56_split3.py` ~ `keras58_kaggle_jena1.py` |
| [day21](day21_0930_keras.ipynb) | 09/30 | `Bidirectional` | `keras/keras58_kaggle_jena2.py` ~ `keras59_Bidirectional3_jena.py` |
| [day21 RAG](day21_0930_rag.ipynb) | 09/30 | 채팅 모델과 `AIMessage`, `PromptTemplate`, LCEL 체인, 출력 파서 | `RAG/rag01_add_api_keys.py` ~ `rag09_output_parser02.py` |
| [day22](day22_1001_keras.ipynb) | 10/01 | 임베딩(토큰화 → 정수 인코딩 → 임베딩), 원핫의 한계, `Embedding` 층과 파라미터, `Tokenizer`, 원핫 전 모양, 패딩 | `keras2/keras60_Tokenizer1.py` ~ `keras61_Embedding04_important.py` |
| [day22 RAG](day22_1001_rag.ipynb) | 10/01 | 임베딩 모델(`OpenAIEmbeddings`, `embed_query`, 차원), 코사인 유사도 | `RAG/rag10_Embedding01.py` ~ `rag10_Embedding02.py` |
| [day23](day23_1002_keras.ipynb) | 10/02 | `reuters`·`imdb` 텍스트 데이터셋, 패딩 길이 정하기, 텍스트 분류 모델, 모델별 차원(Embedding 포함), 텐서플로와 넘파이, `sparse_categorical_crossentropy`, DNN·CNN을 RNN으로, `Reshape` 층 | `keras2/keras62_1_reuters.py` ~ `keras65_Reshape2.py` |
| [day23 RAG](day23_1002_rag.ipynb) | 10/02 | 의미 검색(키워드 검색과 비교), 벡터 저장소 Chroma·FAISS | |
| [day24](day24_1006_keras.ipynb) | 10/06 | RNN 데이터를 `Reshape`로 접어 `Conv2D`에, `Conv1D`, RNN 모델을 Conv1D로(`GlobalAveragePooling1D`), 층별 차원(`Conv1D` 추가) | `keras2/keras66_jena_CNN.py` ~ `keras68_Conv1D_15_man_woman.py` |
| [day24 RAG](day24_1006_rag.ipynb) | 10/06 | 문서 분할(`TextLoader`, `RecursiveCharacterTextSplitter`), 여러 파일 불러오기, 청크 임베딩(`embed_query`·`embed_documents`), Chroma 저장·불러오기·`get`, 유사도 검색, Retriever | `RAG/rag11_Chroma01_save.py` ~ `rag12_Chroma03_save.py` |
| [day25 RAG](day25_1007_rag.ipynb) | 10/07 | RAG(검색 → 붙이기 → 생성), 문서에 없는 질문, RAG 체인(`create_stuff_documents_chain`·`create_retrieval_chain`), 체인 결과 dict, Gradio 챗봇(`ChatInterface`), FAISS 저장·불러오기·저장 구조 | `RAG/rag12_Chroma04_load.py` ~ `rag18_FAISS_gradio.py` |
| [day26](day26_1008_keras.ipynb) | 10/08 | 다중 입력 모델(`Concatenate`), 여러 배열 `train_test_split`, 앙상블과의 차이, 다중 출력 모델, 출력별 loss, 출력에 이어지지 않은 층 | `keras2/keras69_ensemble1.py` ~ `keras69_ensemble3.py` |
| [day26 RAG](day26_1008_rag.ipynb) | 10/08 | PDF 불러오기(`PyPDFLoader`), 쪽별 `metadata`, PDF 분할(`split_documents`), 허깅페이스 임베딩(`HuggingFaceEmbeddings`), 질문 지시문, 임베딩 모델 교체, 요약·결론 질문 | `RAG/rag19_PyPDF_1.py` ~ `rag20_embedding5_chatbot.py` |
| [day27 RAG](day27_1012_rag.ipynb) | 10/12 | 대화 기록(`MessagesPlaceholder`·`HumanMessage`·`AIMessage`), Gradio `history` 형식, 검색은 이번 질문만 | `RAG/rag21_Gradio_history.py` |
| [day28](day28_1013_keras.ipynb) | 10/13 | 가중치 확인(`weights`·`trainable_weights`), 직접 계산, 랜덤 고정(seed), 동결(`trainable = False`), VGG16, `include_top` | `keras2/keras71_trainable_weights1.py` ~ `keras72_1_vgg16_include_top.py` |
| [day28 RAG](day28_1013_rag.ipynb) | 10/13 | 검색 문서 확인(`response['context']`), 유사도 기준값(`similarity_score_threshold`), 프롬프트 규칙 | `RAG/rag22_Gradio_1_doc.py` ~ `rag22_Gradio_3_prompt.py` |
| [day29](day29_1014_keras.ipynb) | 10/14 | 전이학습, 사전 학습 모델, Feature Extraction(동결), Fine Tuning(작은 `learning_rate`), 층별 동결(`layers[i].trainable`), `keras.applications` 모델들 | `keras2/keras73_vgg16_13_cifar10.py` ~ `keras76_all_T_01_cifar10.py` |
| [day30 RAG](day30_1015_rag.ipynb) | 10/15 | 키워드 검색(BM25), 벡터 검색과 비교, 하이브리드 검색(`EnsembleRetriever`·`weights`) | `RAG/rag23_01_bm25.py` ~ `rag23_03_hybrid.py` |
| [day32 LangGraph](day32_1019_langgraph.ipynb) | 10/19 | LangGraph(State·Node·Edge), `TypedDict`, 리듀서 `add_messages`, 그래프 만들기(`StateGraph`·`add_node`·`add_edge`·`compile`·`invoke`), 노드 여러 개 연결 | `LG/lg01_TypedDict.py` ~ `lg04_add_node_edge.py` |
| [day33 LangGraph](day33_1020_langgraph.ipynb) | 10/20 | Tool Calling(`bind_tools`·`tool_calls`), 검색 도구(`TavilySearch`·`DuckDuckGoSearchRun`), `ToolNode`·조건부 엣지(`tools_condition`), 그래프 그림(`draw_mermaid_png`) | `LG/lg05_ToolNode.py` ~ `lg07_ToolNode_graph01.py` |
| [day34 LangGraph](day34_1021_langgraph.ipynb) | 10/21 | 그래프 그림 출력(`BytesIO`·`plt.imshow`), 메모리(`InMemorySaver`·`thread_id`), fan-out / fan-in | `LG/lg07_ToolNode_graph02.py` ~ `lg09_fanout_fanin2_concat.py` |
| [day35 LangGraph·ML](day35_1022_langgraph_ml.ipynb) | 10/22 | 결과 통합 노드(LLM으로 fan-in 결과 정리), 트리 계열 모델(`DecisionTree`·`RandomForest`·`GradientBoosting`·`XGBoost`), `feature_importances_`, XGBoost 중요도 기준(weight·gain·`plot_importance`) | `LG/lg09_fanout_fanin3.py`, `ml/m01_feature_importances01.py` ~ `m01_feature_importances04_graph.py` |
| [day41 NPU](day41_1030_npu.ipynb) | 10/30 | WSL 배포판(`wsl --install --name`·`wsl -l -v`), 윈도우 파일 접근(`/mnt/c`·`explorer.exe`), SSH 키 접속(`ssh -i -p`·`chmod 600`), NPU 상태 확인(`furiosa-smi`), `watch`, 서버 사양 확인(`lscpu`·`free -h`), Miniconda 설치(`curl -O`·`conda init`·`conda create`), 윈도우에서 바로 접속(`.ssh/config`·`icacls`) | — |
| [day42 NPU·LLM](day42_1102_npu.ipynb) | 11/02 | WSL 배포판 삭제·전환(`wsl --unregister`·`wsl -d`), 파일/권한 트러블슈팅(`wslpath`·`chown`·`chmod`), SSH 키 복사 및 원격 접속(`StrictHostKeyChecking=accept-new`), Hugging Face 캐시 관리(`hf cache ls`·`hf cache rm`), Furiosa-LLM NPU 모델 서빙(`Qwen3-8B`·`EXAONE-32B`·`Llama-3.1-8B`), 모델 파라미터(B)와 양자화(FP8·메모리 계산), `fxb build` 사전 컴파일, WSL vs SSH 환경 가이드 | `furiosa/furiosa1/test0001.py` |
| [day42 ML](day42_1102_ml.ipynb) | 11/02 | Hold-out 분할의 한계, K-Fold 교차 검증(5-Fold 분할·데이터 손실 방지·일반화 성능), random_state 착시, K-Fold 검증 데이터(`validation_split`), Stratified K-Fold, 최종 가중치 결정(전체 재학습·앙상블) | `ml/m02_kfold_00_iris.py` ~ `m02_kfold_01_california.py` |
| [day43 NPU](day43_1103_npu.ipynb) | 11/03 | 파이썬에서 모델 올리기(`LLM`·`SamplingParams`·`apply_chat_template`·`generate`), Tool Calling(`tools` 스키마·`tool_choice`·`tool_calls`), `fxb`로 사전 컴파일(`fxb build`·`fxb cache ls`·`fxb add`·`--fxb`) | `furiosa/furiosa1/f02_tutorial.py` ~ `f04_fxb_custom.py` |
| [day43 ML](day43_1103_ml.ipynb) | 11/03 | `train_test_split`과 K-Fold 함께 쓰기(스케일링 위치), `cross_val_predict`, `all_estimators`로 모델 전체 비교 | `ml/m02_kfold_05_kaggle_bike.py` ~ `m05_all_estimators2_kfold.py` |
| [day44 양자화](day44_1104_quantization.ipynb) | 11/04 | 양자화 파이프라인(BF16 → GGUF → Q4_K_M), Ollama(`ollama run`·`ollama list`), llama.cpp 빌드(`cmake -B`·`-j`), 파이썬 가상환경(`venv`·`source`), GGUF 변환(`convert_hf_to_gguf.py`), 양자화 실행(`llama-quantize`) | — |
| [day45 NPU](day45_1105_npu.ipynb) | 11/05 | OpenAI 호환 API로 NPU 서버 추론(`OpenAI`·`models.list()`), LangChain 연결(`ChatOpenAI`·`invoke`), 처리량 측정(`time.perf_counter`·tokens/s), 스트리밍(`stream=True`·`delta.content`·`llm.stream`), 공통 설정 모듈(`get_llm`·`import`) | `furiosa/furiosa1/common.py`, `f01_furiosa_test.py`, `f05_langchain.py` ~ `f07_stream02_lc.py` |
| [day45 파이썬](day45_1105_python.ipynb) | 11/05 | 모듈(`import`·`from … import`), `__name__`과 `__main__`, `if __name__=='__main__':`, 모듈별 이름공간(전역 변수가 모듈마다 따로), 패키지(`machine.car`·`from machine import car, tv`) | `python_pkg/p01_car.py` ~ `p51_from_module.py` |
| [day45 ML](day45_1105_ml.ipynb) | 11/05 | 데이터셋 리스트로 묶어 돌리기(`enumerate`·`np.argmax`), for문 파라미터 튜닝(조합마다 `best_score` 갱신), `GridSearchCV`(`parameters` 딕셔너리 목록·`best_params_`·`best_estimator_`·`best_score_`) | `ml/m06_all_estimators1_datasets.py` ~ `m08_GridSearchCV_02_diabetes.py` |
| [day46 ML](day46_1106_ml.ipynb) | 11/06 | `RandomizedSearchCV`(`n_iter`로 조합 일부만 뽑기·`random_state`), `refit`(최종 재학습과 `best_estimator_`) | `ml/m09_RandomSearchCV_00.py` ~ `m09_RandomSearchCV_02_diabetes.py` |
| [day46](day46_1106_keras.ipynb) | 11/06 | 케라스 모델 하이퍼파라미터 튜닝(모델을 함수로·하이퍼파라미터 딕셔너리·`KerasRegressor` 래핑·`RandomizedSearchCV`) | `keras2/keras77_hyperParameter02_diabetes.py` |
| [day47 NPU](day47_1109_npu.ipynb) | 11/09 | 지연 시간 반복 측정(평균·prefill과 decode), 첫 응답 시간(`first_time`·`break`·`next(iter(...))`), `usage_metadata`(`output_tokens`·`cache_read`·TPS) | `furiosa/furiosa1/f08_pkg01_invoke.py`, `furiosa2/f11_basic.py` ~ `f18_compare.py` |
| [day47 ML](day47_1109_ml.ipynb) | 11/09 | `HalvingGridSearchCV`(적은 샘플로 조합 걸러내기·`factor`·`min_resources`·`max_resources`·iter 수) | `ml/m10_HalvingGridSearchCV_00.py` |
| [day48 NPU](day48_1110_npu.ipynb) | 11/10 | 동시 요청과 continuous batching(`ThreadPoolExecutor`·`pool.map`·동시 요청 수별 TPS와 지연), 측정 함수로 묶기(`run_once`·`usage_metadata` 없을 때 `.get`), KV Cache와 `/metrics`(prefix cache 적중률·사용률) | `furiosa/furiosa2/f21_continuous_batching1.py` ~ `f22_kv_cache2.py` |
| [day48 파이썬](day48_1110_python.ipynb) | 11/10 | `map`(함수 이름만 넘기기·`list()`로 꺼내기), `lambda`(한 줄 함수·조건식·`map`과 함께) | `python/p01_map.py` ~ `p02_lambda3.py` |
| [day49 NPU](day49_1111_npu.ipynb) | 11/11 | 요청 처리량(RPS와 TPS·순차와 동시·동시 요청 수별 비교), 요청 대기(`submit`·`futures`·`max_workers`), 적중률 전후 차이 계산, 서버 상태 확인(`/metrics` 거르기·`num_requests_running`) | `furiosa/furiosa2/f21_continuous_batching3.py`, `f23_prefix_cache1.py` ~ `f29_check_server_metric.py` |
| [day50](day50_1112_keras.ipynb) | 11/12 | 활성화 함수 그래프(sigmoid·tanh·relu·silu·mish·elu·selu·leaky_relu 식 직접 구현·`np.arange`·`plt.plot`) | `keras2/keras78_01_simoid.py` ~ `keras78_08_leaky_relu.py` |
| [day51 NPU](day51_1113_npu.ipynb) | 11/13 | 스케줄링 모드(eager와 overlap·`--enable-overlap-scheduling`·서버 재시작과 `EBUSY`) | `furiosa/furiosa2/f30_overlap_eager1.py` ~ `f30_overlap_eager2.py` |
| [day51](day51_1113_keras.ipynb) | 11/13 | softmax(합이 1인 비율·파이 차트), 경사하강법(기울기 반대 방향으로 이동·`lr * 기울기`), `learning_rate`(고정 폭으로 옮겨 보기·진동), TensorBoard(`log_dir`·`tensorboard --logdir`) | `keras2/keras78_09_softmax.py` ~ `keras80_Tensorboard.py` |
| [day52 판다스](day52_1116_pandas.ipynb) | 11/16 | 결측치 처리 방법(`dropna`·`fillna`·`ffill`/`bfill`·보간·모델), `interpolate`(앞뒤 값을 직선으로 이음·양 끝 처리), Imputer(`SimpleImputer`·`strategy`·`KNNImputer`·`IterativeImputer`), `loc`와 `iloc`(행 이름과 행 번호·콤마 인덱싱) | `pandas/pd01_imputation1_interpolate.py` ~ `pd06_loc_iloc2_range.py` |
| [day53 판다스](day53_1117_pandas.ipynb) | 11/17 | 조건 인덱싱(`df[df['시가'] >= 1100]`·True/False Series), 이상치(`np.percentile`·IQR·1.5배 경계·`np.where`), 박스 플롯(`plt.boxplot`·`axhline`·`subplot`), 이상치 처리(NaN으로 바꿔 `interpolate`·`bfill`) | `pandas/pd06_loc_iloc3_condition.py` ~ `pd07_outlier2.py` |
| [day54 NPU](day54_1118_npu.ipynb) | 11/18 | 도구 정의(`@tool`·타입 힌트·독스트링·`add.args`), 도구 등록(`--enable-auto-tool-choice`·`--tool-call-parser hermes`·`bind_tools`·`tool_calls`), 도구 실행(`add.invoke`), 추론에 밀려 잘리는 호출(`finish_reason`) | `furiosa/furiosa2/f31_tool_test.py` ~ `f33_tool_invoke.py` |
| [day54 파이썬](day54_1118_python.ipynb) | 11/18 | 데코레이터(함수를 받아 기능을 덧붙여 돌려줌·`@deco`·`wrapper`·`return wrapper`), 실행 시간 측정 데코레이터(`time.perf_counter`) | `python/p03_Decorator.py` ~ `p04_Deco_timer.py` |
| [day56](day56_1120_keras.ipynb) | 11/20 | `BatchNormalization`(층을 지난 값을 배치 단위로 평균 0·분산 1), BN과 활성화 함수 순서(BN → ReLU와 ReLU → BN), XOR 문제(직선 하나로 가를 수 없는 문제·정답률 75%·AI 1차 겨울) | `keras2/keras81_BatchNormalization1.py` ~ `keras81_BatchNormalization2.py`, `ml/m11_1_and.py` ~ `m11_4_xor_unsolved.py` |
| [day57 NPU](day57_1123_npu.ipynb) | 11/23 | Agent(`create_agent`·`messages`·도구 실행과 재투입까지 반복), 메시지 흐름(`HumanMessage`·`AIMessage`·`ToolMessage`), `system_prompt`, `config`(`recursion_limit`), 도구 실행 중 오류, 반복 입력(`while`·`input`) | `furiosa/furiosa2/f35_agent1.py` ~ `f39_agent_project.py` |
| [day58 ML](day58_1124_ml.ipynb) | 11/24 | 앙상블(배깅·보팅·부스팅), 배깅(`BaggingClassifier`·`bootstrap`·`max_samples`·RandomForest와의 차이), 보팅(`VotingClassifier`·`estimators`), 하드 보팅과 소프트 보팅, 스태킹(예측값을 컬럼으로 모아 새 데이터셋), `StackingClassifier`·`StackingRegressor`(`cv`로 컬럼 만들기) | `ml/m12_Bagging01_california.py` ~ `m15_Stacking03_cancer.py` |
| [day59 ML](day59_1125_ml.ipynb) | 11/25 | 모델 저장·불러오기(joblib·pickle·`save_model`), 파라미터 묶어 넘기기(`**`·`set_params`), 조기 종료(`early_stopping_rounds`·`eval_set`·`best_iteration`), 상관계수(`df.corr()`·히트맵·직선 관계만 봄) | `ml/m16_joblib1_save.py` ~ `m19_correlation_coefficient3.py` |
| [day62 토치](day62_1130_torch.ipynb) | 11/30 | 토치용 WSL 배포판(`wsl --install Ubuntu-24.04 --name`·VS Code 원격 연결), 설치 순서(apt → miniconda → `conda create` → `pip3 install torch torchvision`), CUDA 툴킷과 libcuda 충돌(세그폴트로 종료), 장치 지정(`.cuda()`·`set_default_device`·`.device`), 텐서 변환(`FloatTensor`·`unsqueeze`), 선형회귀 훈련 루프(`nn.Linear`·`MSELoss`·`SGD`·`zero_grad`→`backward`→`step`) | `torch/torch01_gpu.py` ~ `torch04_1.py` |
| [day63 토치](day63_1201_torch.ipynb) | 12/01 | 윈도우 토치 환경(`--index-url`로 CUDA 라인 지정), 기울기 누적(`backward()`가 `.grad`에 더함·`step()`이 읽어 갱신·텐서플로는 배치마다 초기화·안 지우면 걸음이 줄지 않아 수렴하지 못함), `zero_grad`(`set_to_none=True`가 기본·훈련 함수 맨 위), 누적을 일부러 쓰는 경우(작은 배치로 `backward()`만 반복), 평가와 추론(`model.eval()`·`torch.no_grad()`·`grad_fn`), 장치 옮기기(`torch.device`·`.to(DEVICE)`·장치가 섞일 때 나는 에러) | `torch/torch04_1.py` ~ `torch04_2_gpu.py` |
| [day64 토치](day64_1202_torch.ipynb) | 12/02 | 입력 표준화(`torch.mean`·`torch.std`·`dim=0`·예측할 값에도 같은 기준), `no_grad`(`requires_grad`·`grad_fn`·`backward()`가 막히는 이유), 층 쌓기(`nn.Sequential`), 입력과 출력 열 수(`nn.Linear(3, 5)`·`x.T`·열 수가 안 맞을 때 나는 에러), 텐서에서 값 꺼내기(`.item()`·`.tolist()`·`detach().cpu().numpy()`), train/test 분리(스케일 기준은 train에서만) | `torch/torch05_scale.py` ~ `torch09_train_test1.py` |
| [day65 토치](day65_1203_torch.ipynb) | 12/03 | 연쇄법칙(겉미분·속미분·`dL/dw = dL/dh · dh/dw`·가중치 갱신 한 번), 활성화 함수를 층으로(`nn.ReLU()`·`nn.SiLU()`), `torch.tensor`(`dtype=torch.float32`·csv에서 읽은 y는 `.values`·넘파이로 바꿔야 하는 자리), 이진분류(`nn.Sigmoid()`·`nn.BCELoss()`·`np.round`·인자 순서), 회귀(출력층 비움·`nn.MSELoss()`·`r2_score`) | `torch/torch09_train_test2.py` ~ `torch11_regression02_diabetes.py` |
| [day68 토치](day68_1208_torch.ipynb) | 12/08 | 다중분류(출력층에 활성화를 붙이지 않고 `nn.CrossEntropyLoss()`가 softmax와 원핫을 안에서 처리·출력층 노드는 클래스 수·`y`는 `long` 1차원·`torch.argmax(dim=1)`로 라벨), 과제별 설정(회귀·이진·다중 비교), 랜덤 고정(`random.seed`·`np.random.seed`·`torch.manual_seed`·`torch.cuda.manual_seed`) | `torch/torch12_multiclass_00_iris.py` ~ `torch13_fix_random.py` |
| [day69 토치](day69_1209_torch.ipynb) | 12/09 | 모델 클래스(`nn.Module` 상속·`super().__init__()`·`__init__`에 층을 속성으로 두고 `forward`에 순서·`model(x)`가 `forward`를 부름·`forward` 이름을 틀렸을 때), 케라스 층 옮기기(`nn.Conv2d`·`nn.Conv1d`·`nn.AdaptiveAvgPool2d(1)`·축 순서 `(N, C, H, W)`·`Flatten` 뒤 입력 수 계산) | `torch/torch14_class00_iris.py` ~ `torch14_class08_wine.py` |
| [day69 파이썬](day69_1209_python.ipynb) | 12/09 | 상속(`class Son(Father)`·`super().__init__(name)`·자식에 `__init__`이 있으면 부모 것은 자동으로 돌지 않음), 클래스 변수(`Father.c`·`self.c`·`super().c`·클래스 바깥에서는 `super(Son, bbb)`) | `python/p05_class_init01.py` ~ `p05_class_init02.py` |
| [day72 토치](day72_1214_torch.ipynb) | 12/14 | `TensorDataset`(x와 y를 쌍으로 묶음·`len`은 쌍의 수·`[0]`은 튜플), `DataLoader`(`batch_size`·`shuffle`·`len`은 배치 개수·인덱싱 안 됨), 배치 훈련 루프(배치마다 `zero_grad`~`step`·에폭 손실은 배치 평균·예측을 모아 `torch.cat`) | `torch/torch15_DataLoader00_iris.py` ~ `torch15_DataLoader08_wine.py` |
| [day73 토치](day73_1215_torch.ipynb) | 12/15 | torchvision 데이터셋(`MNIST(path, train=True, download=True)`·`[0]`은 `(PIL 이미지, 라벨)`·train과 test를 따로 만듦), 스케일링과 펴기(`.data`·`.targets`·`/255.`·`reshape(-1, 784)`), 층 묶어서 정의(`nn.Sequential`을 클래스 속성으로), 에폭마다 검증(`(y_predict == y_batch).float().mean()`) | `torch/torch16_1_mnist.py` |
| [day74 토치](day74_1216_torch.ipynb) | 12/16 | transform(`Compose`로 묶어 `transform=`으로 등록·`ToTensor`가 축 순서·자료형·0~1 변환을 한 번에·`Resize`), `nn.Conv2d`(채널 수만 적음·`padding` 기본값 0), `nn.MaxPool2d`(2 × 2에서 하나씩·나머지는 버림), Flatten(`x.view(x.shape[0], -1)`·`nn.Flatten()`·입력 수는 채널 × 세로 × 가로), 모델 구조 확인(`print(model)`·`torchinfo`의 `summary`) | `torch/torch16_2_mnist_transfroms.py` ~ `torch18_summary.py` |
| [day76 토치](day76_1218_torch.ipynb) | 12/18 | `nn.RNN`(`input_size`는 `input_dim`·`hidden_size`는 `units`·`batch_first` 기본값 `False`·`timesteps`는 인자에 없음·바이어스 두 벌이라 케라스보다 파라미터가 많음), RNN의 반환값(모든 시점의 히든 스테이트와 마지막 시점의 히든 스테이트·`x, _`로 받음), 히든 스테이트 고르기(`x[:, -1, :]`로 마지막만·`reshape`로 모두 이어 붙임·`nn.Linear` 입력 수가 달라짐), 데이터 하나 예측(`(1, 3, 1)`로 맞춤·`model.eval()`과 `torch.no_grad()`를 다시 적음), `view`와 `contiguous`(`view`는 복사하지 않아 저장 순서가 어긋나면 거부·`reshape`는 복사·`batch_first` 출력이 연속적이지 않은 이유), `nn.LSTM`(인자는 `nn.RNN`과 같음·두 번째 반환값만 `(h_n, c_n)`·파라미터 4배) | `torch/torch19_RNN1.py` ~ `torch21_lstm1.py` |
| [day78 토치](day78_1222_torch.ipynb) | 12/22 | 커스텀 데이터셋(`Dataset` 상속·`__init__`·`__len__`·`__getitem__`·`dataset[2]`가 `__getitem__`을 부름), 텐서로 바꾸는 자리(리스트를 그대로 반환하면 리스트에 싸여 `float64`·`__getitem__`에서 매번 vs `__init__`에서 한 번), MNIST에 적용(`unsqueeze(1)`로 채널 축·`y.long()`·`Resize` 없이 28에서 시작하면 `16 * 1 * 1`) | `torch/torch22_CustomDataset1.py` ~ `torch23_CustomDataset5_Mnist.py` |
| [day80 토치](day80_1224_torch.ipynb) | 12/24 | 커스텀 데이터셋으로 시계열 자르기(`__getitem__`에서 `x[idx : idx + timesteps]`·`__len__`은 `len(x) - timesteps`·스케일링은 `__init__`에서 한 번), 정답의 모양(출력 `(N, 1)`에 정답 `(N,)`이면 `nn.MSELoss`가 브로드캐스트), 특성 여러 개 넣기(`input_size`를 특성 수로·`nn.Linear` 입력은 `hidden_size` 그대로) | `torch/torch24_netflix.py` |

## 참조 문서

여러 날에 걸친 내용을 묶은 문서입니다

- [Furiosa NPU 서버](furiosa_server.md) — 서버 사양·conda 환경·패키지 버전·`furiosa-llm serve` 명령 모음 (day41 ~ day57 실습 환경, 11/26 종료)
- [오픈클로 · 헤르메스를 LangGraph로 묶기](openclaw_langgraph.md) — 양쪽 CLI의 연결 지점과 서브프로세스·게이트웨이 RPC·MCP·프록시 네 가지 방법, 상단 그래프 뼈대

## 주제별 찾아보기

개념·키워드로 찾으려면 [주제별 찾아보기](index.md)를 엽니다. 분류 14개, 묶음 안은 날짜순

[Keras](index.md#데이터-준비) · [파이썬·넘파이·판다스](index.md#파이썬넘파이판다스) · [LangChain](index.md#langchain) · [머신러닝](index.md#머신러닝) · [NPU 서빙](index.md#npu-서빙)

## 작성 규칙

- 노트북 제목은 `#`, 대단원은 `##`, 소단원은 `###`
- 요약이 아니라 **개념·설명 위주**로 씁니다. 섹션 안의 순서는 개념 한 줄 → 필요한 이유 → **종류·규칙**(번호) → 설명·예제
  - 필요한 이유는 `**필요한 이유**` 라벨 없이 문장으로 바로 씁니다
  - 종류·규칙은 `1. 이름 : 설명` 형태로 번호를 매기고, 세부 설명은 `-` 하위 목록으로
  - 실습 결과표에는 **결과 해석**(왜 그런 결과인지)을 붙입니다
- 섹션 번호: 대단원 `## N. 개념명`, 소단원 `### N-M. 개념명` (예: `### 3-3. 순전파(Forward)와 역전파(Backward)`)
  - 곁가지·함정·예외는 모두 `cf)`를 개념명 앞에 붙입니다. 번호는 붙이지 않고 `####`로 대단원 맨 뒤에 둡니다
  - 제목은 명사형·동명사형으로 끝냅니다. 서술형 문장은 `cf)`를 붙일 때만 씁니다
  - `index.md`의 `§N` 참조가 깨지지 않도록 대단원 번호를 바꾸면 `index.md`도 같이 고칩니다
- 주제별 찾아보기(`index.md`)는 `- 개념 — 설명 — [dayNN §N](파일)` 한 줄로, 알맞은 분류·키워드 묶음 안에 날짜순으로 넣습니다
- 실행 결과는 저장하지 않고, 기대값을 코드 주석으로 적습니다
- 그림은 `assets/`에 두고 이미지로 참조. 직접 그린 다이어그램은 SVG, 캡처·사진은 PNG (노트북에 인라인 HTML/SVG를 넣지 않음)
  - SVG는 viewBox 크기의 흰 배경 `<rect fill="#ffffff">`를 맨 먼저 그립니다. 배경이 투명하면 어두운 테마에서 박스 밖 글씨가 보이지 않습니다
- 줄바꿈은 `<br/>` 대신 빈 줄(문단 구분)로
