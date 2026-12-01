import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

# 선형회귀 훈련 루프 직접 쓰기 - nn.Linear, MSELoss, SGD

# 1. 데이터
x = np.array([1, 2, 3])
y = np.array([1, 2, 3])

# x = torch.FloatTensor(x)
# print(x)        # tensor([1., 2., 3.])
# print(x.shape)  # torch.Size([3])
# print(x.size()) # torch.Size([3])

# 행렬 형태로 데이터를 변환해줘야 함
x = torch.FloatTensor(x).unsqueeze(1)
print(x)        # tensor([[1.], [2.], [3.]])
print(x.shape)  # torch.Size([3, 1])
print(x.size()) # torch.Size([3, 1])

y = torch.FloatTensor(y).unsqueeze(1)
print(y.size()) # torch.Size([3, 1])

# 요즘에 주로 사용하는 방식
# x = torch.tensor(x, dtype=torch.float32)
# y = torch.tensor(y, dtype=torch.float32)
# print(x)
# print(x.size())

# 2. 모델 구성
# model = Sequential()
# model = add(Dense(1, input_dim=1))    # (output, input)
model = nn.Linear(1, 1) # (input, output)

# 3. 컴파일, 훈련
# model.compile(loss='mse', optimizer='adam')
criterion = nn.MSELoss()                                # loss = 'mse'에 해당
# optimizer = optim.Adam(model.parameters(), lr=0.009)   # optimizer='adam'에 해당
optimizer = optim.SGD(model.parameters(), lr=0.0099)

def train(model, criterion, optimizer, x, y):
    # model.train()     # 훈련 모드(default)
    optimizer.zero_grad()

    hypothesis = model(x)   # 예측값

    loss = criterion(hypothesis, y) # 원값과 예측값의 차이(loss=mse(), sigma(y-hypothesis)^2/n)
    ######### 여기까지가 순전파 #########

    loss.backward() # 기울기(gradient) 값까지만 계산

    optimizer.step()    # 가중치 갱신

    return loss.item()  # loss만 return하면 뒤에 자료형까지 같이 반환

epochs = 1000
for epoch in range(1, epochs + 1):
    loss = train(model, criterion, optimizer, x, y)
    print("epoch: {}, loss: {}".format(epoch, loss))

# 4. 평가, 예측
# loss = model.evaludate(x, y)
def evaluate(model, criterion, x, y):   # 추론 부분엔 가중치 갱신이 필요없음 - 순전파만(optimizer는 파라미터에 넣지 않음)
    model.eval()    # 평가 모드(Dropout, BatchNormalization 배제)

    with torch.no_grad():
        y_predict = model(x)
        loss2 = criterion(y, y_predict)

    return loss2.item()

final_loss = evaluate(model, criterion, x, y)
print('Final Loss: ', final_loss)

result = model(torch.Tensor([[4]]))     # Final Loss:  0.0001886005629785359
print('Predict of 4: ', result)         # Predict of 4:  tensor([[4.0275]], grad_fn=<AddmmBackward0>)
print('Predict of 4: ', result.item())  # Predict of 4:  4.0275421142578125