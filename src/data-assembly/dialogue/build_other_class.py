from bs4 import BeautifulSoup
import pandas as pd
import os
import csv
import re, unicodedata
from collections import Counter

def get_own_content(li):
    speaker = None
    raw = None
    dialog_fixed = None
    context_note = ""

    def walk(node):
        nonlocal speaker, raw, dialog_fixed, context_note
        for child in node.children:
            name = getattr(child, 'name', None)

            if name in ('ul', 'li'):
                return  # stop since this is a nested reply OR a sibling wrongly nested due to unclosed tags. necessary for the irregular html errors

            if name == 'div' and 'npc' in (child.get('class') or []):
                speaker = child.get_text(strip=True)

            if name == 'span':
                classes = child.get('class') or []
                if 'npcplayer' in classes:
                    speaker = 'Player'
                elif 'dialog' in classes:
                    raw = child.get_text(strip=True)
                    dialog_fixed = ' '.join(child.get_text().split())
                elif 'context' in classes:
                    title = child.get('title', '')
                    context_note = title.replace('NodeContext:', '').replace('InternalNodeContext:', '').strip()

            if name and name not in ('ul', 'li'):
                walk(child)

    walk(li)
    return speaker, raw, dialog_fixed, context_note

def parse_dialogue_file(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        soup = BeautifulSoup(f, 'html.parser')

    synopsis_tag = soup.find('span', class_='synopsis')
    synopsis = synopsis_tag.get_text(strip=True) if synopsis_tag else ""

    lines = []
    for li in soup.find_all('li'):
        speaker, raw, dialog_fixed, context_note = get_own_content(li)
        if speaker and raw:
            lines.append((speaker, raw, dialog_fixed, context_note))

    return synopsis, lines

def walk_and_parse(root_folder, output_csv, speakers=None):
    # speakers: optional set of lowercase names; None = keep everyone
    with open(output_csv, 'w', newline='', encoding='utf-8') as out:
        writer = csv.writer(out)
        writer.writerow(['act_or_folder', 'filepath', 'synopsis', 'speaker', 'line', 'line_fixed', 'context_note'])
        for dirpath, _, filenames in os.walk(root_folder):
            for fname in filenames:
                if fname.endswith('.html'):
                    full_path = os.path.join(dirpath, fname)
                    rel_path = os.path.relpath(dirpath, root_folder)
                    parts = rel_path.split(os.sep)
                    act_label = parts[1] if len(parts) > 1 else parts[0]
                    synopsis, lines = parse_dialogue_file(full_path)
                    for speaker, line, line_fixed, context_note in lines:
                        if speakers is None or speaker.lower() in speakers:
                            writer.writerow([act_label, full_path, synopsis, speaker, line, line_fixed, context_note])

PLACEHOLDER = re.compile(
    r'\[[A-Za-z0-9_]+_[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\]'
)
def clean_line(s):
    s = re.sub(r'<br\s*/?>', ' ', s, flags=re.I)
    s = unicodedata.normalize('NFKC', s)
    s = s.replace('“', '"').replace('”', '"').replace('‘', "'").replace('’', "'")
    s = s.replace('|', ' ').replace('*', '')
    s = PLACEHOLDER.sub('[NAME]', s)
    return ' '.join(s.split())

# walk_and_parse('BG3 Dialogue (1.6)', 'all_dialogue_full.csv')

df = pd.read_csv('all_dialogue_full.csv')

# COMPANIONS = ['Gale', 'Shadowheart', 'Lae\'zel', 'Karlach']
# others = df[df['speaker'].isin(COMPANIONS)].copy()

# others = others[others['act_or_folder'] != 'Act3']

# bark_files = [
#     'BG3 Dialogue (1.6)/Dialogs/Global/BG_PointAndClick/GLO_BG_PointNClick_Gale_NarrativeArc_Start.html',
#     'BG3 Dialogue (1.6)/Dialogs/Global/BG_PointAndClick/GLO_BG_PointNClick_Shadowheart_NarrativeArc_Start.html',
#     'BG3 Dialogue (1.6)/Dialogs/Global/BG_PointAndClick/GLO_BG_PointNClick_Karlach_NarrativeArc_Start.html',
#     'BG3 Dialogue (1.6)/Dialogs/Global/BG_PointAndClick/GLO_BG_PointNClick_Laezel_NarrativeArc_Start.html',
# ]

# before = others['speaker'].value_counts()
# removed = others[others['filepath'].isin(bark_files)]
# others_step = others[~others['filepath'].isin(bark_files)]
# after = others_step['speaker'].value_counts()

# # 1. every file matched something
# missing = [f for f in bark_files if f not in set(removed['filepath'])]
# print("Files that matched nothing:", missing)

# # 2. which speaker's lines were removed from which file
# print(removed.groupby(['speaker', 'filepath']).size())

# # 3. per-companion before / removed / after
# summary = pd.DataFrame({
#     'before': before,
#     'removed': removed['speaker'].value_counts(),
#     'after': after,
# }).fillna(0).astype(int)
# print(summary)

# # 4. totals add up
# assert len(others) - len(removed) == len(others_step)
# print(f"Total: {len(others)} -> {len(others_step)} (removed {len(removed)})")

# others_step.to_csv('quick_check.csv', index=False)

# others_step = pd.read_csv('quick_check.csv')

# review = (others_step[others_step['act_or_folder'].isin(['Companions', 'Camp'])]   # match your folder labels
#           .drop_duplicates(['speaker', 'filepath'])
#           [['speaker', 'filepath', 'synopsis']]
#           .sort_values(['speaker', 'synopsis']))
# review['exclude'] = False
# print(len(review), review['speaker'].value_counts())   # sanity check on workload
# review.to_csv('others_review.csv', index=False)

# old = pd.read_csv('others_review.csv')            # partially marked sheet
# marked = old.groupby('filepath')['exclude'].any() # True if marked it for any companion
# seen = set(old.iloc[:177]['filepath'])            # files already gone through

# new = (others_step[others_step['act_or_folder'].isin(['Companions', 'Camp'])] 
#        .groupby('filepath')
#        .agg(synopsis=('synopsis', 'first'),
#             speakers=('speaker', lambda s: ', '.join(sorted(s.unique()))),
#             n_lines=('line', 'size'))
#        .reset_index())

# new['exclude'] = new['filepath'].map(marked).fillna(False)
# new['already_reviewed'] = new['filepath'].isin(seen)
# new = new.sort_values(['already_reviewed', 'synopsis'])   # unreviewed files first

# print(len(new), new['already_reviewed'].sum(), "already done")
# new.to_csv('others_review_v2.csv', index=False)

# reviewed = pd.read_csv('others_review_v2.csv')
# excluded_files = set(reviewed.loc[reviewed['exclude'] == True, 'filepath'])

# mask = others_step['filepath'].isin(excluded_files)
# print("removing:", mask.sum())
# print(others_step[mask]['speaker'].value_counts())

# others_clean = others_step[~mask]
# print(others_clean['speaker'].value_counts())

# sampling equal amount of lines from each of the four companions

# TARGET = 851
# ast = pd.read_csv('astarion_dialogue_final_v2.csv')
# props = ast['act_or_folder'].value_counts(normalize=True)
# quota = (props * TARGET).round().astype(int)

# pool = others_clean.groupby(['speaker', 'act_or_folder']).size().unstack(fill_value=0)
# print(quota)
# print(pool)
# print((pool - quota) < 0)

# samples = []
# for comp, g in others_clean.groupby('speaker'):
#     for folder, n in quota.items():
#         samples.append(g[g['act_or_folder'] == folder].sample(n=n, random_state=42))
# other_df = pd.concat(samples)

# print(other_df.groupby('speaker').size())          # ~851 each
# print(len(other_df))                               # should land near 3,403
# print(other_df.groupby('speaker')['line'].apply(lambda s: s.duplicated().sum()))
# print(other_df['line'].str.split().str.len().describe())

# once the checks look right:
# other_df.to_csv('other_dialogue_final.csv', index=False)

ast = pd.read_csv('astarion_dialogue_final_v2.csv')
oth = pd.read_csv('other_dialogue_final.csv')

reparsed = pd.read_csv('reparsed_lines.csv')

lookup = (reparsed[['filepath', 'speaker', 'line', 'line_fixed']].drop_duplicates(['filepath', 'speaker', 'line']))

n_ast, n_oth = len(ast), len(oth)
ast = ast.merge(lookup, on=['filepath', 'speaker', 'line'], how='left', validate='m:1')
oth = oth.merge(lookup, on=['filepath', 'speaker', 'line'], how='left', validate='m:1')

ast['line_clean'] = ast['line_fixed'].apply(clean_line)
oth['line_clean'] = oth['line_fixed'].apply(clean_line)

# general sweep for nonalphanumeric chars, since i've noticed rogue <br> tags and now pipes ||

# def odd_chars(series):
#     return Counter(ch for s in series for ch in s if not (ch.isalnum() or ch == ' '))

# print("astarion:", odd_chars(ast['line_clean']).most_common(25))
# print("other:   ", odd_chars(oth['line_clean']).most_common(25))

# focused 'general' sweep for characters that seem strange given the dialogue, e.g. _, []

# for name, d in [('astarion', ast), ('other', oth)]:
#     s = d['line_clean']
#     print(name,
#           'underscore/asterisk/pipe:', s.str.contains(r'[_*|]').sum(),
#           '| stray brackets:', s.str.replace('[NAME]', '', regex=False).str.contains(r'[\[\]]').sum(),
#           '| uuid-like:', s.str.contains(r'[0-9a-f]{8}-[0-9a-f]{4}').sum())

# quick clean for non-dialogue rows - this is literally 2 rows, one per class, but easy fix
# pat = 'tadpole connection moment'
# ast = ast[~ast['line_clean'].str.lower().str.contains(pat, regex=False)].reset_index(drop=True)
# oth = oth[~oth['line_clean'].str.lower().str.contains(pat, regex=False)].reset_index(drop=True)
# print(len(ast), len(oth))

# print((ast['line_clean'].str.len() == 0).sum(), (oth['line_clean'].str.len() == 0).sum())   # want 0, 0

# ast.to_csv('astarion_dialogue_clean_v3.csv', index=False, encoding='utf-8')
# oth.to_csv('other_dialogue_clean_v2.csv', index=False, encoding='utf-8')

# round-trip check
# a2 = pd.read_csv('astarion_dialogue_clean_v3.csv', keep_default_na=False)
# o2 = pd.read_csv('other_dialogue_clean_v2.csv', keep_default_na=False)
# assert len(a2) == len(ast) and len(o2) == len(oth)
# assert (a2['line_clean'] == ast['line_clean']).all() and (o2['line_clean'] == oth['line_clean']).all()
