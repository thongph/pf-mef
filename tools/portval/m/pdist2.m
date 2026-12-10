function D = pdist2(A, B)
D = sqrt(max(sum(A.^2,2) - 2*A*B' + sum(B.^2,2)', 0));
end
