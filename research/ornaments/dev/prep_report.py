from pathlib import Path
f=Path('dev/method-release.md');s=f.read_text();i=s.index('Если результат установки звезды'); j=s.index('\n',i)
s=s[:i]+'Если нет пути или результат установки звезды не подтверждён, работа прекращается: это может стоить всех очков.'+s[j:]
s=s.replace('Принцип из `chess-play/current/play_real.py`','Принцип из `/home/robot/chess-play/current/play_real.py`')
f.write_text(s)
f=Path('dev/check_diags.py');s=f.read_text().replace("['spruce','sync']", "['spruce','sync','retest']");f.write_text(s)
f=Path('dev/protocol.md');s=f.read_text().replace('A="$HOME/winter-agents/ornaments"','export A="$HOME/winter-agents/ornaments"').replace('W="$HOME/sorbonne-sim/winter-20261216"','export W="$HOME/sorbonne-sim/winter-20261216"');f.write_text(s)
