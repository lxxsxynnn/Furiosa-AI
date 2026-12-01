import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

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
# optimizer = optim.Adam(model.parameters(), lr=0.01)   # optimizer='adam'에 해당
optimizer = optim.SGD(model.parameters(), lr=0.01)

def train(model, criterion, optimizer, x, y):
    optimizer.zero_grad()

    hypothesis = model(x)   # 예측값

    loss = criterion(hypothesis, y) # 원값과 예측값의 차이(loss=mse(), sigma(y-hypothesis)^2/n)
    ######### 여기까지가 순전파 #########

    loss.backward() # 기울기(gradient) 값까지만 계산

    optimizer.step()    # 가중치 갱신

    return loss.item()  # loss만 return하면 뒤에 자료형까지 같이 반환

epochs = 100
for epoch in range(1, epochs + 1):
    loss = train(model, criterion, optimizer, x, y)
    print("epoch: {}, loss: {}".format(epoch, loss))
