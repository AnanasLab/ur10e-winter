"""Build both versions of the report on the host. No other executors."""
from assemble import rows, span, n, col, add, checked, intro, Path, sys
from errors_section import misses
from evidence import series_note, changes, strict_note
from portability import transfer
from latency import age_note
from checkpoints import check_note
from late_links import note as links_note
from approach import note as approach_note
from render_report import webpage, Check
from PIL import Image


def load(name):return Path('dev/'+name).read_text().strip()

def summary(rs):
    stars=add(rs,'star');cnt=len(rs);nballs=add(rs,'balls');score=add(rs,'score');potential=add(rs,'maximum');acc=100*score/potential
    return [(f'{score} / {potential}','очков за серию'),(n(acc)+'%','от суммы максимумов'),(f'{stars} / {cnt}','звёзд засчитано'),(f"{nballs} / {add(rs,'total_balls')}",'шаров засчитано')]


def build(preview=False):
    dataset=checked('early' if preview else 'release');rs,balls,moves,archive,sha=dataset
    timeline='report/'+('base/' if preview else '')+'timeline.png'
    assert Path(timeline).exists()
    parts=[intro(*dataset)]
    if not preview:
        parts.extend([load('conclusions.md'),age_note()])
    parts.append(misses(rs,balls,moves))
    if not preview:parts.extend([approach_note(), check_note(), links_note(), load('case-pair.md')])
    parts.extend([f'![Журнал судьи: непрерывные интервалы зачёта и прерванные контакты]({timeline})',load('method-release.md'),load('development.md')])
    if not preview:
        assert len({sha,checked('early')[-1],checked('second')[-1]})==3
        parts.extend([changes(),strict_note(),load('inspection-note.md'),transfer(rs)])
    parts.append(load('protocol.md'))
    text='\n\n'.join(parts)+'\n'
    result=webpage(text,summary(rs),load('report.css'))
    print('MD chars',len(text),'HTML size',len(result.encode()),'stats',summary(rs))
    ch=Check()
    if preview:
        ch.feed(result);ch.close();assert not ch.stack;print('images',ch.images,'links',len(ch.links));return
    for p in (timeline,'report/ruptures.png','report/transfer.jpg','report/loss.jpg','report/verification.jpg'):
        with Image.open(p) as im:print(p,im.size);im.verify()
    dest=Path('REPORT.md');dest.write_text(text)
    ch.verify(result);assert ch.images==5
    Path('REPORT.html').write_text(result)
    print('Done',sha)

if __name__=='__main__':build('preview' in sys.argv)
