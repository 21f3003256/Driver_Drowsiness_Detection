function q = st_prctile(x, p)
%ST_PRCTILE  Percentile without the Statistics Toolbox (linear interpolation).
x = sort(x(:));  x = x(~isnan(x));
if isempty(x), q = NaN; return; end
n = numel(x);
r = 1 + (n - 1) * p / 100;
lo = floor(r);  hi = min(n, lo + 1);
q = x(lo) + (r - lo) * (x(hi) - x(lo));
end
