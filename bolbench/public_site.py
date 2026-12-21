"""Export only aggregate benchmark results for the static website."""

import json
import shutil
from pathlib import Path


def export_public_site(site=Path('site')):
    site = Path(site)
    data = json.loads((site / 'results.json').read_text(encoding='utf-8'))
    allowed = ('demo', 'partial', 'compared_clips', 'region_counts', 'speaker_counts',
               'engines', 'leaderboard', 'regions', 'gaps')
    public = {key: data[key] for key in allowed}
    (site / 'summary.json').write_text(
        json.dumps(public, ensure_ascii=False, indent=2) + '\n', encoding='utf-8'
    )
    shutil.copyfile(site / 'heatmap.png', site / 'wer_heatmap.png')


if __name__ == '__main__':
    export_public_site()
