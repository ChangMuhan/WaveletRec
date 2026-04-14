clear; clc; close all;
%% 1. 系统参数与图像加载

[img, map] = imread('mustscene.tiff'); 
if ~isempty(map)
    img = ind2gray(img, map); 
elseif size(img, 3) >= 3
    img = rgb2gray(img(:, :, 1:3)); 
end
img = double(imresize(img, [768, 768])); 
[H, W] = size(img);
B = 8;               % patch size
N_B = B * B; 

sample_rates = 0.2:0.2:0.8;
recon_alg = 'Linprog'; 

%% 2. 获取二维稀疏变换基 Psi (修改为离散小波变换 DWT)
% 保存当前小波延拓模式并设置为周期延拓 (保证变换前后维度一致, 系数刚好为 B 个)
oldMode = dwtmode('status', 'nodisp');
dwtmode('per', 'nodisp');

wave_name = 'haar'; % 小波名称，可更改为 'db2', 'sym4' 等
w_level = log2(B);  % 分解层数 (对于 B=8，level=3)

% 获取小波分解的长度结构 L (通过对同等长度的全零信号分解得到)
[~, L] = wavedec(zeros(B, 1), w_level, wave_name);

% 构造 1D DWT 的逆变换矩阵 (Psi_1D)
% 解释：小波变换矩阵的逆矩阵，其列向量即为小波基向量
Psi_1D = zeros(B, B);
for idx = 1:B
    c = zeros(B, 1);
    c(idx) = 1; % 构造单位脉冲小波系数
    Psi_1D(:, idx) = waverec(c, L, wave_name); % 重构得到对应的基向量
end

% 恢复原来的小波延拓模式
dwtmode(oldMode, 'nodisp');

% 对于二维图像块(BxB)拉直成的向量，其对应的二维DWT变换矩阵是1D小波矩阵的克罗内克积
Psi = kron(Psi_1D, Psi_1D); % 大小为 N_B x N_B

%% 3. 将图像划分为非重叠的块 (利用内置函数 im2col)
% blocks 是一个 N_B x num_blocks 的矩阵，每一列是一个 8x8 块拉直后的向量
blocks = im2col(img, [B, B], 'distinct'); 
num_blocks = size(blocks, 2);

%% 4. 核心压缩与重构过程
figure('Name', '基于分块的CS重建', 'Position', [100, 100, 1000, 300]);
subplot(1, length(sample_rates)+1, 1);
imshow(uint8(img)); 
title('original image');

psnr_list = zeros(1, length(sample_rates));

for i = 1:length(sample_rates)
    M_B = floor(sample_rates(i) * N_B); % 每个块的测量数
    
    % 生成高斯观测矩阵 Phi (M_B x N_B)
    Phi = randn(M_B, N_B) / sqrt(M_B); 
    
    % 传感矩阵 A = Phi * Psi (M_B x N_B)
    A = Phi * Psi;
    
    blocks_rec = zeros(size(blocks)); % 用于存放重构的块
    
    fprintf('使用分块 %s 算法, 采样率 %.1f, 进度: ', recon_alg, sample_rates(i));
    
    % 优化设置
    if strcmp(recon_alg, 'Linprog')
        options = optimoptions('linprog', 'Display', 'none');
        f = ones(2*N_B, 1);
        Aeq = [A, -A];
        lb = zeros(2*N_B, 1);
    end
    
    % 逐块进行压缩和重构
    for k = 1:num_blocks
        if mod(k, 100) == 0
            fprintf('.'); % 打印进度条
        end
        
        x = blocks(:, k);     % 取出一个块 (N_B x 1)
        y = Phi * x;          % 线性观测 (M_B x 1)
        
        switch recon_alg
            case 'Linprog'
                beq = y;
                uv = linprog(f, [], [], Aeq, beq, lb, [], options);
                s_hat = uv(1:N_B) - uv(N_B+1:2*N_B);
                
            case 'Lasso'
                [s_hat_all, ~] = lasso(A, y, 'NumLambda', 1, 'Lambda', 1e-4);
                s_hat = s_hat_all(:, 1);
                
            case 'OMP'
                s_hat = wmpalg('OMP', y, A, 'maxerr', {'L2', 1e-3});
        end
        
        % 逆变换恢复该图像块
        blocks_rec(:, k) = Psi * s_hat;
    end
    fprintf(' 完成!\n');
    
    % 利用内置函数 col2im 将拉直的向量重新拼接为 256x256 的二维图像
    img_rec = col2im(blocks_rec, [B, B], [H, W], 'distinct');
    
    % 计算 PSNR
    psnr_list(i) = psnr(uint8(img_rec), uint8(img)); 
    
    % 显示重构图像
    subplot(1, length(sample_rates)+1, i+1);
    imshow(uint8(img_rec)); 
    title(sprintf('Sample rate: %.1f\nPSNR: %.2fdB', sample_rates(i), psnr_list(i)));
end

%% 5. 绘制 PSNR 曲线
figure('Name', 'PSNR vs 采样率 (分块CS)');
plot(sample_rates, psnr_list, '-bo', 'LineWidth', 2, 'MarkerSize', 8);
grid on;
xlabel('采样率 (M/N)');
ylabel('PSNR (dB)');
% 修改绘图标题，标注使用 DWT 基
title(['内置 ', recon_alg, ' 算法分块重建性能 (2D DWT基, 块大小 ', num2str(B), 'x', num2str(B), ')']);