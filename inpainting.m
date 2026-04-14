% main_block_inpainting.m - 基于分块处理的图像修复 (Block Inpainting)
clear; clc; close all;

%% 1. 系统参数与图像加载
img = imread('cameraman.tif'); 
img = double(imresize(img, [768, 768])); % 减小尺寸以加快 linprog 运行速度
[H, W] = size(img);

% ----- 参数设置 -----
B = 8;               % 块大小
N_B = B * B;         
loss_rates = [0.3, 0.5, 0.7]; % 像素丢失率或噪声强度 (可根据不同噪声类型调整)
recon_alg = 'Linprog'; 

% 新增：选择噪声类型
% 可选值: 'Missing' (随机丢失像素), 'Gaussian' (高斯噪声), 'SaltPepper' (椒盐噪声)
noise_type = 'Missing'; 

%% 2. 构造二维 DWT 稀疏基 Psi (保持你的 DWT 逻辑)
oldMode = dwtmode('status', 'nodisp');
dwtmode('per', 'nodisp');
wave_name = 'haar'; 
w_level = log2(B);  
[~, L] = wavedec(zeros(B, 1), w_level, wave_name);
Psi_1D = zeros(B, B);
for idx = 1:B
    c = zeros(B, 1);
    c(idx) = 1; 
    Psi_1D(:, idx) = waverec(c, L, wave_name); 
end
dwtmode(oldMode, 'nodisp');
Psi = kron(Psi_1D, Psi_1D); 

%% 3. 图像分块
blocks = im2col(img, [B, B], 'distinct'); 
num_blocks = size(blocks, 2);

%% 4. 核心修复过程
figure('Name', sprintf('图像修复任务 - 噪声类型: %s', noise_type), 'Position', [100, 100, 1200, 400]);
subplot(1, length(loss_rates)+1, 1);
imshow(uint8(img)); 
title('Original');

for i = 1:length(loss_rates)
    loss_rate = loss_rates(i);
    
    % --- 根据选择生成损坏的图像和掩码 ---
    switch noise_type
        case 'Missing'
            % 1. 随机像素丢失
            mask_full = rand(H, W) > loss_rate;
            img_corrupted = img .* mask_full; 
            
        case 'Gaussian'
            % 2. 高斯噪声 (loss_rate 视为方差)
            % 注意: 高斯噪声下所有像素都被污染，掩码全为1。
            % 现有的等式约束 linprog 会强制拟合含噪点，去噪效果可能有限。
            img_corrupted = double(imnoise(uint8(img), 'gaussian', 0, loss_rate));
            mask_full = ones(H, W);
            
        case 'SaltPepper'
            % 3. 椒盐噪声 (loss_rate 视为噪声密度)
            img_corrupted = double(imnoise(uint8(img), 'salt & pepper', loss_rate));
            % 将变成 0 或 255 的噪点视为丢失像素 (掩码为 0)
            mask_full = (img_corrupted ~= 0) & (img_corrupted ~= 255);
            img_corrupted = img_corrupted .* mask_full; % 抹去噪点以便按 inpainting 处理
            
        otherwise
            error('未知的噪声类型，请选择 Missing, Gaussian 或 SaltPepper');
    end
    
    % 将掩码也进行分块，以便逐块提取已知像素
    mask_blocks = im2col(mask_full, [B, B], 'distinct');
    corrupted_blocks = im2col(img_corrupted, [B, B], 'distinct');
    blocks_rec = zeros(size(blocks)); 
    
    fprintf('处理中: 噪声强度 %.2f, 算法 %s... ', loss_rate, recon_alg);
    
    % 预定义 linprog 参数 (加速)
    f = ones(2*N_B, 1);
    lb = zeros(2*N_B, 1);
    options = optimoptions('linprog', 'Display', 'none');

    for k = 1:num_blocks
        x_block = corrupted_blocks(:, k); % 获取当前损坏块
        m_block = mask_blocks(:, k);      % 当前块的掩码向量
        
        % 找到当前块中"已知/干净"像素的索引
        known_indices = find(m_block > 0);
        
        % 如果块内像素全部丢失，直接跳过（保持为0）或者可以填均值
        if isempty(known_indices)
            blocks_rec(:, k) = 0;
            continue;
        end
        
        y = x_block(known_indices);      % 观测值：仅包含未丢失的像素
        
        % 构造局部的选择矩阵 Phi (从单位矩阵中挑出对应的行)
        I_full = eye(N_B);
        Phi_local = I_full(known_indices, :); 
        
        % 传感矩阵 A = Phi_local * Psi
        A = Phi_local * Psi;
        
        % 求解 l1 最小化 (s_hat 是小波系数)
        Aeq = [A, -A];
        beq = y;
        uv = linprog(f, [], [], Aeq, beq, lb, [], options);
        
        if isempty(uv) % 如果无解，保持原样
            blocks_rec(:, k) = x_block;
        else
            s_hat = uv(1:N_B) - uv(N_B+1:2*N_B);
            % 逆变换恢复
            blocks_rec(:, k) = Psi * s_hat;
        end
    end
    fprintf('完成!\n');
    
    img_rec = col2im(blocks_rec, [B, B], [H, W], 'distinct');
    psnr_val = psnr(uint8(img_rec), uint8(img));
    
    % 显示结果：上半部分展示损坏图，下半部分展示修复图
    subplot(1, length(loss_rates)+1, i+1);
    combined_view = [uint8(img_corrupted); uint8(img_rec)]; % 拼接对比
    imshow(combined_view);
    title(sprintf('Rate: %.2f\nPSNR: %.2fdB', loss_rate, psnr_val));
end