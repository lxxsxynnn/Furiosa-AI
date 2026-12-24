# CNN 실습 흐름

## 1. 전체 흐름

![클래스별 폴더를 생성기로 읽어 넘파이 배열로 만들고, train과 test로 나눠 저장한 뒤, 모델을 훈련하고 예측값을 라벨로 되돌리는 여섯 단계. 각 단계에서 나오는 것과 정해야 할 것을 함께 표시한 그림](assets/cnn-pipeline.svg)

---

## 2. 단계마다 정하는 것

| 단계 | 정하는 것 | 처음에는 |
|---|---|---|
| ② 읽기 | `target_size` | `(100, 100)` |
| | `color_mode` | 컬러면 `'rgb'` |
| | `class_mode` | 클래스 2개면 `'binary'`, 3개 이상 `'categorical'` |
| | `batch_size` | **전체 장수보다 크게** |
| ④ 나누기 | `train_size`, `stratify` | `0.75`, `stratify=y` |
| ⑤ 모델 | 깊이, `filters` | 블록 3개, `32 → 64 → 128` |
| | 출력층, loss | §4-3 표대로 |
| ⑤ 훈련 | `epochs`, `batch_size` | 크게, `32` |
| ⑥ 예측 | 확률을 라벨로 | 노드 1개면 `round`, 여럿이면 `argmax` |

**건드리지 않는 것** — 표준값이 있어서 고민할 필요가 없음

| 항목 | 값 |
|---|---|
| `kernel_size` | `(3, 3)` |
| `padding` | `'same'` |
| `strides` | `1` |
| `optimizer` | `'adam'` |
| `learning_rate` | 기본 `0.001` |
| `Flatten` / `GAP` | `GAP` |

---

## 3. 데이터

### 3-1. 폴더가 곧 라벨

`flow_from_directory`에 넘긴 경로의 **바로 아래 하위 폴더**가 클래스가 됨

```
man-woman/          <- 이 경로를 넘긴다
├── man/            <- 라벨 0
└── woman/          <- 라벨 1
```

```python
datagen = ImageDataGenerator(rescale=1./255)

xy = datagen.flow_from_directory(
    'C:/study/_data/image/man-woman/',
    target_size=(100, 100),
    batch_size=27200,       # 전체 27167장보다 크게
    class_mode='binary',
    color_mode='rgb',
    shuffle=False,
)
# Found 27167 images belonging to 2 classes.
```

- 알파벳순으로 0부터 번호를 매김. `xy.class_indices`로 확인 가능
- train/test가 나뉘지 않은 데이터는 상위 폴더를 넘기고, 배열이 된 뒤에 나눔

### 3-2. class_mode가 y의 형태를 정함

| class_mode | y | 쓰는 때 |
|---|---|---|
| `'binary'` | `(N,)` 0/1 | 클래스 2개 |
| `'categorical'` | `(N, 클래스 수)` 원핫 | 클래스 3개 이상 |

- 여기서 정한 것이 뒤의 출력층과 loss를 그대로 정함
- `'categorical'`은 원핫까지 만들어 주므로 `to_categorical`을 따로 부르지 않음
- 케라스 기본 데이터셋(`mnist`, `fashion_mnist` 등)은 생성기를 안 거치므로 y가 번호로 옴

```python
# 케라스 기본 데이터셋을 원핫으로 바꿀 때
ohe = OneHotEncoder(sparse_output=False)
y_train = ohe.fit_transform(y_train.reshape(-1, 1))     # 2차원을 받는다
y_test = ohe.transform(y_test.reshape(-1, 1))           # test는 transform만
```

### 3-3. batch_size는 전체보다 크게

npy로 저장하려면 배열이 하나여야 하므로 배치를 1개로 만듦

- 훈련할 때 쓰는 `batch_size`와 이름만 같고 뜻이 다름. 여기서는 **한 번에 꺼낼 장수**

### 3-4. 이터레이터에서 꺼내기

`flow`와 `flow_from_directory`가 돌려주는 것은 배열이 아니라 이터레이터. 꺼낸 것이 튜플일 수도 배열일 수도 있음

| 만들 때 | 꺼내면 |
|---|---|
| `flow(x)` | 배열 |
| `flow(x, y)` | 튜플 `(x, y)` |
| `flow_from_directory(..., class_mode='binary')` | 튜플 `(x, y)` |
| `flow_from_directory(..., class_mode=None)` | 배열 |

```python
x, y = xy[0]            # 0번 배치를 꺼내 튜플 언패킹
print(x.shape, y.shape) # (27167, 100, 100, 3) (27167,)

it = datagen.flow(arr, batch_size=1)    # y를 안 넘기면
batch = next(it)                        # 튜플이 아니라 배열
print(batch.shape)                      # (1, 150, 150, 3)
```

- **y가 있으면 튜플, 없으면 배열.** `flow`에 y를 안 넘기면 만들 방법이 없어서 x만 나옴
- 꺼내는 방법은 두 가지. `xy[0]`은 0번 배치, `next(xy)`는 다음 배치
- `next`는 부를 때마다 새로 만들므로, 같은 것을 두 번 보려면 변수에 담아 둠
- 튜플에 `.shape`을 쓰면 `AttributeError`

### 3-5. reshape

모델은 언제나 `(장수, 세로, 가로, 채널)` 4차원을 받음. 손에 든 배열이 다르면 맞춰야 함

| 손에 든 것 | 문제 | 하는 일 |
|---|---|---|
| `(60000, 28, 28)` | 채널 축이 없음 | `reshape(-1, 28, 28, 1)` |
| `(100, 100, 3)` | 장수 축이 없음 | `reshape(1, 100, 100, 3)` |
| `(60000, 28, 28)` | DNN에 넣음 | `reshape(-1, 28 * 28)` |

```python
x_train = x_train.reshape(-1, 28, 28, 1)    # 흑백이라 채널 축이 생략돼 있음
arr = np.expand_dims(arr, axis=0)           # reshape(1, ...)과 같은 일
```

- 값의 개수는 그대로 두고 칸 나누는 방법만 바뀌므로 **앞뒤의 곱이 같아야 함**
- `-1`은 나머지에서 자동 계산. `78400`을 `reshape(-1, 28, 28, 1)`하면 `78400 ÷ 784 = 100`
- 컬러는 이미 4차원이라 그냥 들어감

### 3-6. 스케일과 나누기

```python
x_train = x_train / 255.        # 생성기를 안 거치면 직접 나눈다

train_x, test_x, train_y, test_y = train_test_split(
    x, y,
    train_size=0.75,
    shuffle=True,
    random_state=243,
    stratify=y,                 # y가 원핫이면 y.argmax(axis=1)
)
```

- 생성기에 `rescale=1./255`를 주면 꺼낼 때 자동으로 0~1이 됨
- 클래스 순서대로 정렬돼 있으므로 `shuffle=True`와 `stratify`가 필요함

### 3-7. 증폭으로 훈련셋 늘리기

원본에서 일부를 뽑아 변형한 뒤 **원본에 이어붙임**. 과적합일 때 씀

![원본 60000장에서 무작위로 40000장을 뽑아 flow로 이동과 회전을 적용하고, 그 결과를 원본에 이어붙여 100000장으로 만드는 과정. 원본은 그대로 남는다](assets/augment-flow.svg)

```python
augment_size = 40000

# ① 검증셋을 원본에서 먼저 떼어낸다. 증폭은 훈련셋에만 적용
x_train, x_val, y_train, y_val = train_test_split(
    x_train, y_train, test_size=0.2, random_state=42, stratify=y_train,
)

# ② 훈련셋에서 무작위로 뽑기. 라벨도 같은 번호로 같이
randidx = np.random.randint(x_train.shape[0], size=augment_size)
x_augmented = x_train[randidx].copy()
y_augmented = y_train[randidx].copy()

# ③ flow로 변형. 배치를 통째로 꺼냄
xy_augmented = data_gen.flow(   # rescale이 여기서 걸려 0~1이 된다
    x_augmented, y_augmented,
    batch_size=augment_size,
    shuffle=False,
).next()

# ④ 스케일을 맞추고 원본에 붙이기
x_train = x_train / 255.
x_val = x_val / 255.
x_train = np.concatenate((x_train, xy_augmented[0]))
y_train = np.concatenate((y_train, xy_augmented[1]))

model.fit(x_train, y_train, validation_data=(x_val, y_val), ...)
```

- 원본을 **대체하는 것이 아니라 추가**함. 원본과 변형본이 둘 다 있어야 "같은 것인데 조금 다르게 생긴 경우"를 배움
- 라벨은 변형되지 않음. 셔츠를 5도 돌려도 셔츠임
- `.copy()`는 원본과 메모리를 끊기 위함
- 테스트 데이터에는 적용하지 않음

### 3-8. randint와 choice

둘 다 무작위로 번호를 뽑는데, **중복을 끌 수 있느냐**가 다름

| | 중복 | 비고 |
|---|---|---|
| `np.random.randint(n, size=k)` | 항상 허용 | 끌 수 없음 |
| `np.random.choice(n, size=k)` | 허용 (기본값) | `replace=True` |
| `np.random.choice(n, size=k, replace=False)` | 금지 | `k > n`이면 에러 |

- 40000개에서 `randint`로 25000개를 뽑으면 실제로 서로 다른 것은 18,581개. 어떤 번호는 6번까지 뽑힘
- 증폭에서는 **중복이 문제되지 않음.** 같은 장이 여러 번 뽑혀도 변형이 매번 다르게 들어가므로 서로 다른 이미지가 됨
- `randint`는 위쪽 끝을 포함하지 않음. `randint(40000)`은 39,999까지라 `shape[0]`을 그대로 넣어도 인덱스를 벗어나지 않음
- `choice`는 배열에서 직접 뽑거나 확률을 지정할 수 있음

---

#### cf) validation_split을 쓰면 검증셋이 전부 증폭본이 됨

`validation_split`은 **섞기 전 데이터의 마지막 x%**를 떼어감. 증폭본을 뒤에 붙이면 뒷부분이 전부 증폭본임

```
x_train  [0 ~ 49999]      원본
         [50000 ~ 74999]  증폭본
                 ↑
         마지막 20% = 60000~74999  →  전부 증폭본
```

- 증폭본은 훈련셋에 있는 원본을 변형한 것이라, 이미 본 이미지로 검증하는 셈
- 테스트는 변형 없는 원본인데 검증은 변형된 이미지라, 서로 다른 것을 재게 됨
- `EarlyStopping`과 `ModelCheckpoint`가 이 `val_loss`를 보고 판단하므로 기준이 어긋남
- **증폭 전에 `train_test_split`으로 검증셋을 떼어내고 `validation_data`로 넘김**

## 4. 모델

특징을 뽑는 부분과 분류하는 부분 둘로 나뉨

![100×100×3 입력이 Conv2D와 MaxPool 블록을 세 번 지나며 가로세로는 100→50→25→12로 줄고 채널은 3→32→64→128로 늘어난 뒤, GAP으로 128개 값이 되고 Dense(64)를 거쳐 출력층으로 가는 흐름](assets/cnn-block-flow.svg)

### 4-1. 특징을 뽑는 부분

`Conv2D` + `MaxPool` 한 쌍이 블록. 3~4개 쌓음

```python
model.add(Conv2D(32, (3, 3), padding='same', activation='relu', input_shape=(100, 100, 3)))
model.add(MaxPool2D())
model.add(Conv2D(64, (3, 3), padding='same', activation='relu'))
model.add(MaxPool2D())
model.add(Conv2D(128, (3, 3), padding='same', activation='relu'))
model.add(MaxPool2D())
```

- `MaxPool`이 가로세로를 절반씩 줄이고, `filters`는 두 배씩 늘림
- `filters`를 늘리는 이유는 뒤로 갈수록 앞 층의 무늬를 조합하게 되어 종류가 많아지기 때문
- `input_shape`은 첫 층에만. 두 번째 이후에 써도 무시됨
- `activation`을 빠뜨리면 그 층은 선형이라 뒤 층과 합쳐져 한 층이나 마찬가지가 됨

### 4-2. 분류하는 부분

`GAP`으로 1차원을 만들고 `Dense` 하나를 거쳐 출력층으로 감

```python
model.add(GlobalAveragePooling2D())     # (12, 12, 128) > (128,)
model.add(Dropout(0.2))
model.add(Dense(64, activation='relu')) # 출력층보다 넓게
model.add(Dense(10, activation='softmax'))
```

- `Flatten`이면 `12 × 12 × 128 = 18,432`개라 다음 `Dense` 파라미터가 100만 개를 넘음
- `GAP`은 채널마다 평균 하나라 128개
- 출력 직전에 좁히면 정보가 걸러짐. `Dense(10) → Dense(10)`처럼 같은 크기가 이어지는 것도 마찬가지

### 4-3. 출력층과 loss

y의 형태·노드 수·활성화·loss는 한 묶음. y가 정해지면 나머지 셋이 따라옴

| y | 출력층 | loss |
|---|---|---|
| `(N,)` 0/1 | `Dense(1, 'sigmoid')` | `binary_crossentropy` |
| `(N, 클래스 수)` 원핫 | `Dense(클래스 수, 'softmax')` | `categorical_crossentropy` |
| `(N,)` 번호 | `Dense(클래스 수, 'softmax')` | `sparse_categorical_crossentropy` |

```python
model.add(Dense(10, activation='softmax'))
model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['acc'])
```

- `sigmoid`는 노드 하나를 0~1로 눌러 주고, `softmax`는 노드들의 합이 1이 되도록 나눠 줌
- **노드 1개에 softmax를 쓰면 항상 1.0**이 나옴. 나눌 상대가 없기 때문. 기울기가 0이라 학습이 안 됨
- 어긋나면 `Shapes (None, 1) and (None, 10) are incompatible` 형태로 걸림. **뒤쪽 숫자**만 비교하면 됨

---

## 5. 훈련과 예측

### 5-1. EarlyStopping

`epochs`는 크게 잡고 멈추는 일은 콜백에 맡김

```python
es = EarlyStopping(
    monitor='val_loss',
    mode='min',
    patience=40,                    # epochs의 10~20%
    restore_best_weights=True,      # 가장 좋았던 시점으로 되돌림
)

os.makedirs(path, exist_ok=True)    # 폴더가 없으면 저장할 때 에러
mcp = ModelCheckpoint(
    monitor='val_loss', mode='min', save_best_only=True,
    filepath=path + 'best.keras',
)

model.fit(x_train, y_train, epochs=100, batch_size=32,
          validation_split=0.2,
          callbacks=[es, mcp])      # 만들어만 두고 안 넘기면 동작하지 않음
```

### 5-2. 예측값을 라벨로

`predict`는 확률을 돌려주므로 정확도를 재려면 라벨로 바꿔야 함

```python
y_predict = model.predict(x_test)

# 노드 1개
y_predict = np.round(y_predict)

# 노드 여러 개
y_predict = np.argmax(y_predict, axis=1)
y_test = np.argmax(y_test, axis=1)      # 정답이 원핫일 때만
```

- 노드 1개일 때 그 값은 **라벨 1일 확률**
- 정답이 이미 번호면 `argmax`를 하면 안 됨. 1차원이라 `AxisError`가 남

### 5-3. 사진 한 장으로 예측

파일 하나를 직접 읽을 때는 훈련 때와 같은 전처리를 손으로 해야 함

```python
img = load_img(path + 'test.jpg', target_size=(100, 100))   # 훈련 때와 같은 크기
arr = img_to_array(img)                 # (100, 100, 3)
arr = np.expand_dims(arr, axis=0)       # (1, 100, 100, 3)
arr = arr / 255.                        # 훈련 때 줄였으면 여기서도

model = load_model(path + 'best.keras')
prob = model.predict(arr)[0][0]
```

- 폴더 생성기는 스케일을 자동으로 맞춰 주지만 이 경로는 0~255가 그대로 나옴
- `.keras` 파일에 구조와 가중치가 같이 들어 있어 `load_model` 한 번으로 끝남. 예측만 할 거면 `compile`도 필요 없음

---

## 6. 튜닝

### 6-1. 상태 판단

![훈련 loss와 검증 loss의 네 가지 조합. 과소적합은 둘 다 높은 채로 멈추고, 과적합은 훈련만 내려가고 검증이 다시 올라가며, 잘 된 경우는 둘 다 낮게 붙어 있고, 학습이 안 되는 경우는 둘 다 평평함](assets/loss-diagnosis.svg)

| 훈련 loss | 검증 loss | 상태 | 할 일 |
|---|---|---|---|
| 높음 | 높음 | 과소적합 | 깊이·`filters`를 키움, 더 오래 학습 |
| 낮음 | 높음 | 과적합 | 증폭, `Dropout` |
| 낮음 | 낮음 | 잘 됨 | 멈춤 |
| 줄지 않음 | — | 학습이 안 됨 | §4-3 확인, `learning_rate` |

- 과소적합은 키우고 과적합은 줄임. 손대는 방향이 정반대이므로 상태를 먼저 정함
- "정확도가 낮다"만 보고는 어느 쪽인지 알 수 없음

### 6-2. 순서

1. `epochs`를 작게 줘서 한 바퀴 돌려 봄
2. 과적합될 때까지 키움
3. `Dropout`과 증폭으로 되돌림

- 처음부터 규제를 걸면 학습을 못 하는 것인지 규제가 센 것인지 구분되지 않음
- 한 번에 하나만 바꿈. 둘을 같이 바꾸면 무엇이 효과였는지 모름
- `Dropout`은 0.2~0.5, 증폭은 §3-7

---

## 7. 기준 구조

복붙해서 시작하고, 여기서 한 항목씩 바꿔 가며 효과를 봄

```python
model = Sequential()
model.add(Conv2D(32, (3, 3), padding='same', activation='relu', input_shape=(100, 100, 3)))
model.add(MaxPool2D())
model.add(Conv2D(64, (3, 3), padding='same', activation='relu'))
model.add(MaxPool2D())
model.add(Conv2D(128, (3, 3), padding='same', activation='relu'))
model.add(MaxPool2D())
model.add(GlobalAveragePooling2D())
model.add(Dropout(0.2))
model.add(Dense(64, activation='relu'))
model.add(Dense(10, activation='softmax'))      # 출력층과 loss는 §4-3
```

- `Dropout`은 과적합이 확인된 뒤에 넣음
- 깊이와 `filters`부터 건드리고, 나머지는 §2의 고정값을 유지

---

#### cf) 에러 없이 결과만 달라지는 곳

에러가 나면 바로 알지만, 아래는 그대로 실행되고 결과만 달라짐

1. **`batch_size`가 전체보다 작음** — 앞에서부터 그 수만큼만 담기고 뒤쪽 클래스가 통째로 빠짐
2. **저장 쪽을 고치고 다시 안 돌림** — 훈련 쪽은 코드가 아니라 디스크의 npy를 읽음
3. **노드 1개에 softmax** — 항상 1.0이 나와 기울기가 0. epoch를 아무리 돌려도 그대로
4. **사진 한 장에 스케일 안 맞춤** — 모델이 본 적 없는 0~255가 들어감
5. **`np.tile` 뒤 `reshape`** — `tile`은 가로로 이어붙이므로 `(28, 28)`을 그대로 늘리면 `(28, 2800)`이 됨. 여기서 784개씩 끊으면 한 행만 반복된 줄무늬가 나옴. 한 줄로 편 뒤에 `tile`해야 이미지가 유지됨
6. **증폭 결과를 안 붙임** — `flow`에 넣기 전의 배열을 그대로 `concatenate`하면 같은 이미지를 두 번 학습하는 것. 장수는 맞게 늘어나므로 알아채기 어려움
7. **증폭본만 스케일이 다름** — `rescale`이 `flow`를 거친 쪽에만 걸리므로, 원본을 따로 나누지 않으면 한 배열에 0~255와 0~1이 섞임
8. **증폭 뒤에 `validation_split`** — 섞기 전 마지막 x%를 가져가므로 검증셋이 전부 증폭본이 됨 (§3 cf)
9. **클래스가 기울어 있음** — 한쪽으로만 찍어도 그 비율만큼 나옴. man-woman은 0.65
10. **데이터가 쉬움** — rps, horse-or-human은 CG라 구조가 어설퍼도 1.0이 나옴

```python
print(x_train.shape, y_train.shape)
print(x_train.min(), x_train.max())                 # 0.0 1.0 이어야 함
print(np.unique(y_train, return_counts=True))       # 클래스가 다 들어왔는지
print(np.unique(y_predict, return_counts=True))     # 예측이 한쪽으로 쏠렸는지
```

단계마다 `shape`과 `min`·`max`를 찍어 보면 1~8번은 드러남. 9~10번은 예측값이 한쪽으로 쏠렸는지 확인

---
