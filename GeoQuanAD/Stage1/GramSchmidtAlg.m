function Q = GramSchmidtAlg(X)


[m, n] = size(X);
Q = zeros(m, n);  


Q(:,1) = X(:,1) / norm(X(:,1));


for k = 2:n
    
    v = X(:, k);
    
   
    for j = 1:k-1
        v = v - (( Q(:,j)' * X(:,k) ) * Q(:,j));
    end
    
    
    Q(:, k) = v / norm(v);
end