clc;clear;close all
%% 
lstm=load('结果/lstm.mat');%1
emd_lstm=load('结果/emd_lstm.mat');%2
%% 1
disp('1-结果分析-lstm')
result(lstm.true_value,lstm.predict_value)
fprintf('\n')
%% 2
disp('2-结果分析-emd-lstm')
result(emd_lstm.true_value,emd_lstm.predict_value)
fprintf('\n')


%% 画图
figure
plot(lstm.true_value)
hold on;grid on
plot(lstm.predict_value)
plot(emd_lstm.predict_value)
legend('真实值','lstm预测值','emd-lstm预测值')
title('各算法预测效果对比')
ylabel('值')
xlabel('测试集样本')