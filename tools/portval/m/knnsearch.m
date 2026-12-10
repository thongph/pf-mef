function idx = knnsearch(X, Y, varargin)
% minimal shim of MATLAB knnsearch(X, Y, 'k', K): exact Euclidean, ties broken by index (stable sort)
K = varargin{2};
D = sum(Y.^2,2) - 2*Y*X' + sum(X.^2,2)';
idx = zeros(size(Y,1), K);
for i = 1:size(Y,1)
  [~, o] = sort(D(i,:));   % Octave sort is stable
  idx(i,:) = o(1:K);
end
end
