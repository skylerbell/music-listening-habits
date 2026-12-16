function s = commas(n)
%COMMAS  Integer with thousands separators: 28322 -> '28,322'.
s = regexprep(sprintf('%d', round(n)), '(\d)(?=(\d{3})+$)', '$1,');
end
