% SVD_COMPRESS  Truncated-SVD image compression (MATLAB reference implementation).
%   Run from the project root. Needs MATLAB R2016b+ and Image Processing Toolbox (imread/imshow).
clear; clc; close all;

imgPath = fullfile('images','cameraman.png');
ks      = [1 2 3 5 10 20 50 100];
outDir  = 'results_matlab';
if ~exist(outDir,'dir'), mkdir(outDir); end

I = imread(imgPath);
if size(I,3) == 3, I = rgb2gray(I); end
A = double(I);  [m,n] = size(A);

[U,S,V] = svd(A,'econ');
s = diag(S);

f1 = figure; semilogy(s,'LineWidth',1.2); grid on;
xlabel('index i'); ylabel('\sigma_i'); title('Singular values');
saveas(f1, fullfile(outDir,'singular_values.png'));

f2 = figure('Position',[100 100 1300 600]);
subplot(2,5,1); imshow(uint8(A)); title('Original');
fprintf('%4s %8s %8s %8s %7s\n','k','stored','CR','rel.err','PSNR');
for j = 1:numel(ks)
    k  = ks(j);
    Ak = min(max(U(:,1:k)*S(1:k,1:k)*V(:,1:k)', 0), 255);
    err = norm(A-Ak,'fro')/norm(A,'fro');
    p   = 10*log10(255^2/mean((A(:)-Ak(:)).^2));
    cr  = m*n/(k*(m+n+1));
    fprintf('%4d %8d %8.2f %8.4f %7.2f\n', k, k*(m+n+1), cr, err, p);
    subplot(2,5,j+1); imshow(uint8(Ak));
    title(sprintf('k=%d, %.1f dB, %.1f:1',k,p,cr),'FontSize',9);
end
saveas(f2, fullfile(outDir,'reconstructions.png'));
