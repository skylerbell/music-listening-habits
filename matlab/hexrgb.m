function c = hexrgb(h)
%HEXRGB  '#RRGGBB' -> [r g b] in 0..1.
h = char(h);
if h(1) == '#', h = h(2:end); end
c = [hex2dec(h(1:2)) hex2dec(h(3:4)) hex2dec(h(5:6))] / 255;
end
