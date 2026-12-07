import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
# pip install scikit-learn
from sklearn.model_selection import train_test_split

# 훈련 데이터와 평가 데이터 나누기
USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device('cuda' if USE_CUDA else 'cpu')
print('torch: ', torch.__version__, ', using device: ', DEVICE) # torch:  2.15.0+cu132 , using device:  cuda

# 1. 데이터
# numpy 데이터는 건드리지 않음
x = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
y = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])

x_train, x_test, y_train, y_test = train_test_split(
    x, y, train_size=0.7, random_state=123,
)

# 행렬 형태로 데이터를 변환해줘야 함
x_train = torch.FloatTensor(x_train).unsqueeze(1).to(DEVICE)
x_test = torch.FloatTensor(x_test).unsqueeze(1).to(DEVICE)
print(x_train.shape)    # torch.Size([7, 1])
print(x_test.size())    # torch.Size([3, 1])

y_train = torch.FloatTensor(y_train).unsqueeze(1).to(DEVICE)
y_test = torch.FloatTensor(y_test).unsqueeze(1).to(DEVICE)
print(y_train.shape)    # torch.Size([7, 1])
print(y_test.size())    # torch.Size([3, 1])

################ Standard Scaling ################
x_mean = torch.mean(x_train)
x_std = torch.std(x_train)
x_train = (x_train - x_mean) / x_std
x_test = (x_test - x_mean) / x_std
##################################################

# 2. 모델 구성
# model = Sequential()
# model = add(Dense(1, input_dim=1)) # (output, input)
# model = nn.Linear(1, 1).to(DEVICE)   # 이부분 구성한 순간 w(작은 소숫점), b(0)가 생성됨
model = nn.Sequential(
    nn.Linear(1, 5),
    nn.Linear(5, 4),
    nn.Linear(4, 3),
    nn.Linear(3, 2),
    nn.Linear(2, 1),
).to(DEVICE)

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
    loss = train(model, criterion, optimizer, x_train, y_train)
    print("epoch: {}, loss: {}".format(epoch, loss))

# 4. 평가, 예측
# loss = model.evaludate(x, y)
def evaluate(model, criterion, x, y):   # 추론 부분엔 가중치 갱신이 필요없음 - 순전파만(optimizer는 파라미터에 넣지 않음)
    model.eval()    # 평가 모드(Dropout, BatchNormalization 배제)

    with torch.no_grad():
        y_predict = model(x)
        loss2 = criterion(y, y_predict)

    return loss2.item()

final_loss = evaluate(model, criterion, x_test, y_test)
print('Final Loss: ', final_loss)

# [[11]] 예측하기
result = model((torch.Tensor([[11]]).to(DEVICE) - x_mean) / x_std)      # Final Loss:  3.221127249479483e-13
print('Predict of [[11]]: ', result)                                    # Predict of [[11]]:  tensor([[11.0000]], device='cuda:0', grad_fn=<AddmmBackward0>)
print('Predict of [[11]]: ', result.item())                             # Predict of [[11]]:  11.000000953674316