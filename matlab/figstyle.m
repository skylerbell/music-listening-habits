function S = figstyle()
%FIGSTYLE  Colors and type shared by every report figure: the deck's greens, light to dark as r goes from 0 to 1.
S.early  = hexrgb('#A6D49B');  S.late  = hexrgb('#8DC63F');  S.finish  = hexrgb('#1F5A33');   % fills
S.earlyL = hexrgb('#5A9A50');  S.lateL = hexrgb('#6E9A1E');  S.finishL = hexrgb('#1F5A33');   % lines and text
S.cls  = [S.early; S.late; S.finish];
S.clsL = [S.earlyL; S.lateL; S.finishL];
S.ink = hexrgb('#1C2620');  S.muted = hexrgb('#5B675E');  S.hair = hexrgb('#98A39A');
S.rule = hexrgb('#C9D1C4'); S.shade = hexrgb('#E4EADB');  S.neutral = hexrgb('#3D4A42');  S.pale = hexrgb('#B9C3B5');
S.font = 'Helvetica';  S.fs = 8;  S.fsTitle = 8;  S.fsSmall = 7;
S.names = {'Early skip', 'Late skip', 'Finish'};
end
