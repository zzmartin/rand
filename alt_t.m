function [n_guess,n_correct,s,sigma,sol,z,random_time,b_norm_time,sigma_by_median,finding_yi_time,predict_with_yi_time,gpsr_lr_time] = alt_t(k, n, s, z_value,t,tr,sigma)
%k=1000;
%n=4000;
tic
sigma_noise = sigma;
ln_n = tr; %halfed for this version
two_ln_n = 2*ln_n;

%s = n/100;

% Step 1: Generate a zero vector
z = zeros(n, 1);

% Step 2: Randomly choose s unique indices
s_idx = randperm(n, s);

% Step 3: Assign random values (e.g., standard normal) to these indices
%x(idx) = randn(s, 1);
z(s_idx) = z_value;

% A = cell(1, two_ln_n);
% b = cell(1, two_ln_n);
% 
% for idx =1:two_ln_n
%     A{idx} = (1/sqrt(k)) * randn(k, n);
%     b{idx} = A{idx}*z+ (sigma_noise/sqrt(k)) * randn(k, 1);
% end
% random_time=toc;
% 
% tic
% b_norms = zeros(1, ln_n);
% for idx = 1:ln_n
%     b_norms(idx) = norm(b{idx},2);
% end
% b_norm_time=toc;
% 
% tic
% sigma = median(b_norms);
% sigma_by_median=toc;
% 
% tic
% Atbs = zeros(n,ln_n);
% 
% for idx = ln_n+1:two_ln_n       
%         Atbs(:,idx-ln_n) = abs(A{idx}' * b{idx});
% end
% 

m1 = ln_n;
m2 = two_ln_n - ln_n;

% --- draw matrices/vectors ------------------------------------------------
tic
A_first  = (1/sqrt(k)) * randn(k * m1, n);
b_first  = A_first  * z + (sigma_noise/sqrt(k)) * randn(k * m1, 1);

% b_first = sign(b_first); %1bcs
% b_first(b_first==0) = -1;

A_second = (1/sqrt(k)) * randn(k * m2, n);
b_second = A_second * z + (sigma_noise/sqrt(k)) * randn(k * m2, 1);

% b_second = sign(b_second);
% b_second(b_second==0) = -1;

A2_blocks = permute(reshape(A_second, k, m2, n), [3, 1, 2]);  % n × k × m2
random_time = toc;

% --- norms & median on the first half -------------------------------------

tic
B_first  = reshape(b_first, k, m1);          % k × m1, view only
b_norms = vecnorm(B_first, 2, 1);
b_norm_time = toc;

tic
sigma = median(b_norms);
sigma_by_median = toc;

% --- |A' * b| on the second half ------------------------------------------
tic
B2_blocks = reshape(b_second, k, 1, m2);                     % k × 1 × m2
Atbs      = abs(reshape(pagemtimes(A2_blocks, B2_blocks), n, m2));
finding_yi_time = toc;


tic

sq_k_dsigma=sqrt(k)/sigma;
t= t/sq_k_dsigma;
y_count=sum(Atbs > t, 2);
list=find(y_count>ceil(0.5*ln_n));

predict_with_yi_time=toc;




% tic
% [t_sol]=GPSR_BB(b{1},A{1}(:,list),0);
% sol = zeros(n,1); 
% sol(list,1) = t_sol; 
% gpsr_lr_time=toc;

gpsr_lr_time=0;
sol = zeros(n,1); 
sol(list,1) = 1; 

intersection_set = intersect(list, s_idx);
n_correct=length(intersection_set);
n_guess = length(list);
end