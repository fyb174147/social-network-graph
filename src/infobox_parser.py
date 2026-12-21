# -*- coding: utf-8 -*-
"""
Infobox Parser for Vietnamese Politicians.
Extracts structured biographical data, offices held, tenures,
predecessors, successors, and deputy relationships.
"""
import re
from src.config import PROVINCES, PROVINCE_CANONICAL, CENTRAL_AGENCIES

RANK_PREFIX_PATTERN = re.compile(
    r'^(?:(?:Phó\s+Giáo\s+sư|Giáo\s+sư|Tiến\s+sĩ|Thạc\s+sĩ|PGS\.?\s*TS\.?|GS\.?\s*TS\.?|PGS\.?|GS\.?|TS\.?|'
    r'Đại\s+tướng|Thượng\s+tướng|Trung\s+tướng|Thiếu\s+tướng|Đô\s+đốc|Phó\s+Đô\s+đốc|Chuẩn\s+Đô\s+đốc|'
    r'Đại\s+tá|Thượng\s+tá|Trung\s+tá|Thiếu\s+tá|Ông|Bà)\s+)+',
    re.IGNORECASE
)

def clean_person_name(name):
    """Normalize a politician's display name by stripping wiki links, parenthetical notes, and rank/degree prefixes."""
    if not name:
        return ""
    n = name.split('|')[-1].strip()
    n = n.replace('[[', '').replace(']]', '').strip()
    if '(' in n and ')' in n:
        n = n.split('(')[0].strip()
    n = RANK_PREFIX_PATTERN.sub('', n).strip()
    return re.sub(r'\s+', ' ', n).strip()

def canonical_local_org(province):
    """Canonical organization name for a provincial authority, shared across Infobox and NLP."""
    if not province:
        return None
    prov = PROVINCE_CANONICAL.get(province, province)
    return f"Tỉnh ủy / UBND {prov}"

def canonicalize_office_name(office_name):
    """Standardize office title phrasing, tone marks, and strip status notes."""
    if not office_name:
        return ""
    off = office_name.strip()
    # Normalize common Vietnamese tone-mark variants
    for old_v, new_v in (
        ('uỷ', 'ủy'), ('Uỷ', 'Ủy'), ('uý', 'úy'), ('Uý', 'Úy'),
        ('hoà', 'hòa'), ('Hoà', 'Hòa'), ('toà', 'tòa'), ('Toà', 'Tòa'),
        ('khoá', 'khóa'), ('Khoá', 'Khóa')
    ):
        off = off.replace(old_v, new_v)

    # Remove parenthetical status notes like "(Đã bị cách chức)", "(2021–2026)"
    off = re.sub(
        r'\s*\([^)]*(?:cách chức|từ trần|qua đời|tạm quyền|quyền|khuyết|miễn nhiệm|kỷ luật|thôi chức|nghỉ hưu|nhiệm kỳ|\d{4})[^)]*\)',
        '', off, flags=re.IGNORECASE
    )
    # Standardize phrasing of top state titles ("Thủ tướng Chính phủ [nước] Cộng hòa...")
    off = re.sub(
        r'\b(Chủ tịch nước|Thủ tướng Chính phủ|Phó Thủ tướng Chính phủ|Chủ tịch Quốc hội)\s+(?:nước\s+)?(Cộng hòa xã hội chủ nghĩa Việt Nam)\b',
        r'\1 nước \2', off, flags=re.IGNORECASE
    )
    off = re.sub(r'\s*[-–—]\s*', ' - ', off)
    off = re.sub(r'\s+', ' ', off).strip(' .;,:-–—')
    return off

def office_dedup_key(office_name):
    """Normalized comparison key for deduplicating near-identical office titles."""
    k = canonicalize_office_name(office_name).lower()
    k = re.sub(r'\bubnd\b', 'ủy ban nhân dân', k)
    k = re.sub(r'\bhđnd\b', 'hội đồng nhân dân', k)
    k = re.sub(r'\bđbqh\b', 'đại biểu quốc hội', k)
    k = re.sub(r'\btw\b', 'trung ương', k)
    k = re.sub(r'\b(?:cộng hòa xã hội chủ nghĩa việt nam|đảng cộng sản việt nam|nước)\b', ' ', k)
    k = re.sub(r'[-–—,:;.]', ' ', k)
    k = re.sub(r'\s+', ' ', k).strip()
    return k

def clean_wikitext(text):
    """Strip wiki markup, file embeds, templates, references, and HTML tags."""
    if not text:
        return ""
    # Strip references and HTML tags
    t = re.sub(r'<ref[^>]*>.*?</ref>', ' ', text, flags=re.DOTALL)
    t = re.sub(r'<ref[^>]*/>', ' ', t)
    t = re.sub(r'<[^>]+>', ' ', t)
    t = t.replace('&nbsp;', ' ').replace('&ndash;', '–').replace('&mdash;', '—')

    # Handle {{ngày sinh và tuổi|...}}, {{ngày sinh|...}}, {{năm sinh và tuổi|...}}, {{birth date|df=yes|1944|4|14}}
    birth_tpl_pattern = re.compile(
        r'\{\{\s*(?:ngày sinh và tuổi|ngày sinh|năm sinh và tuổi|năm sinh|'
        r'birth[\s_-]*date(?:\s+and\s+age)?|birth[\s_-]*year(?:\s+and\s+age)?|sinh)\b([^}]*)\}\}',
        re.IGNORECASE
    )
    def _replace_birth_tpl(match):
        inner = match.group(1)
        m_y = re.search(r'\b(1[89]\d{2}|20\d{2})\b', inner)
        if not m_y:
            return ' '
        yr = m_y.group(1)
        # Check if month/day follow the year as pipe parameters
        after_yr = inner[m_y.end():]
        md = re.findall(r'\|\s*(\d{1,2})\b', after_yr)
        if len(md) >= 2:
            return f"{yr}-{md[0].zfill(2)}-{md[1].zfill(2)}"
        return yr
    t = birth_tpl_pattern.sub(_replace_birth_tpl, t)

    # Strip remaining templates
    while re.search(r'\{\{[^{}]*\}\}', t):
        t = re.sub(r'\{\{[^{}]*\}\}', ' ', t)
    t = re.sub(r'\{\{[^}]*$', ' ', t)
    t = t.replace('{{', ' ').replace('}}', ' ')

    # Strip File/Image embeds BEFORE converting [[Link|Anchor]] -> Anchor (prevents '25px' artifacts)
    t = re.sub(r'\[\[(?:Tập tin|File|Hình|Image):(?:[^\[\]]|\[\[[^\]]*\]\])*\]\]', ' ', t, flags=re.IGNORECASE)

    # Convert [[Link|Anchor]] -> Anchor
    t = re.sub(r'\[\[(?:[^|\]]*\|)?([^\]]+)\]\]', r'\1', t)
    # Strip stray image size tokens and bold/italic markup
    t = re.sub(r'\b\d{1,4}px\b', ' ', t)
    t = re.sub(r"''+", '', t)
    # Clean whitespace
    t = re.sub(r'\s+', ' ', t).strip()
    return t

def extract_wiki_links(text):
    """Extract list of target wiki links from text [[Link|Anchor]] or [[Link]]."""
    if not text:
        return []
    matches = re.findall(r'\[\[([^\]\|]+)(?:\|[^\]]+)?\]\]', text)
    cleaned = []
    for m in matches:
        m = m.strip()
        if not m.startswith(('Tập tin:', 'File:', 'Hình:', 'Image:', 'Thể loại:', 'Category:')):
            cleaned.append(m)
    return cleaned

def extract_year(text):
    """Extract 4-digit year from string (19xx or 20xx)."""
    if not text:
        return None
    m = re.findall(r'\b(19\d{2}|20\d{2})\b', text)
    if m:
        return int(m[0])
    return None

def extract_all_years(text):
    """Extract all 4-digit years from string."""
    if not text:
        return []
    return [int(y) for y in re.findall(r'\b(19\d{2}|20\d{2})\b', text)]

def _extract_infobox_block(wikitext):
    """Extract the full Infobox {{...}} block using balanced brace matching."""
    m = re.search(
        r'\{\{\s*(?:Thông tin viên chức|Thông tin chính khách|Viên chức|Thông tin nhân vật|Infobox person|Infobox officeholder)\b',
        wikitext,
        re.IGNORECASE,
    )
    if not m:
        return ""
    start = m.start()
    depth = 0
    i = start
    n = len(wikitext)
    while i < n - 1:
        two = wikitext[i:i + 2]
        if two == '{{':
            depth += 1
            i += 2
            continue
        if two == '}}':
            depth -= 1
            i += 2
            if depth <= 0:
                return wikitext[start:i]
            continue
        i += 1
    return wikitext[start:min(n, start + 15000)]


def parse_infobox(wikitext, title):
    """Parse infobox template into structured dictionary."""
    data = {
        'title': title,
        'name': title,
        'birth_year': None,
        'birth_date': None,
        'birth_place': None,
        'hometown': None,
        'death_year': None,
        'education': None,
        'party': 'Đảng Cộng sản Việt Nam',
        'offices': []
    }
    
    info_raw = _extract_infobox_block(wikitext)
    
    # Parse key-value pairs into separate blocks so embedded sub-infoboxes (| embed = yes) never overwrite top offices
    field_blocks = []
    curr_fields = {}
    if info_raw:
        lines = info_raw.split('\n')
        curr_key = None
        curr_val = []
        for idx_l, line in enumerate(lines):
            line_str = line.strip()
            # Start a new block if an embedded Infobox begins after line 0
            if idx_l > 0 and re.match(r'^\{\{\s*(?:Infobox|Thông tin)', line_str, re.IGNORECASE):
                if curr_key:
                    curr_fields[curr_key] = "\n".join(curr_val).strip()
                    curr_key = None
                    curr_val = []
                if curr_fields:
                    field_blocks.append(curr_fields)
                    curr_fields = {}
                continue
            if line_str.startswith('|') and '=' in line_str:
                if curr_key:
                    curr_fields[curr_key] = "\n".join(curr_val).strip()
                k, v = line_str[1:].split('=', 1)
                curr_key = k.strip().lower()
                curr_val = [v.strip()]
            elif curr_key:
                curr_val.append(line_str)
        if curr_key:
            curr_fields[curr_key] = "\n".join(curr_val).strip()
        if curr_fields:
            field_blocks.append(curr_fields)

    raw_fields = {}
    for blk in field_blocks:
        for k, v in blk.items():
            if k not in raw_fields or not raw_fields[k]:
                raw_fields[k] = v
            
    # Extract Name (prefer clean Wikipedia title; strip <br>/<small>/alias suffixes from Infobox name)
    title_clean = clean_person_name(title)
    data['name'] = title_clean or title
    name_field = raw_fields.get('name') or raw_fields.get('tên')
    if name_field:
        primary_name_raw = re.split(
            r'<br|<small|\n|\(|;|,|bí danh|tên thật|tên khác|tên khai sinh',
            name_field,
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0]
        parsed_name = clean_person_name(clean_wikitext(primary_name_raw))
        if parsed_name and len(parsed_name.split()) <= len(title_clean.split()):
            data['name'] = parsed_name
        
    # Extract Birth Date & Birth Year
    bdate_field = raw_fields.get('birth_date') or raw_fields.get('ngày sinh') or raw_fields.get('năm sinh') or raw_fields.get('date_of_birth')
    if bdate_field:
        clean_bd = clean_wikitext(bdate_field)
        data['birth_date'] = clean_bd
        y = extract_year(clean_bd) or extract_year(bdate_field)
        if y and 1850 <= y <= 2005:
            data['birth_year'] = y

    # Parse death_year directly from Infobox death_date / ngày mất fields
    ddate_raw = raw_fields.get('death_date') or raw_fields.get('ngày mất') or raw_fields.get('ngày chết') or raw_fields.get('qua đời') or ''
    if ddate_raw:
        clean_dd = clean_wikitext(ddate_raw)
        yrs_d = [int(x) for x in re.findall(r'\b(1[89]\d{2}|20[0-2]\d)\b', ddate_raw) if 1920 <= int(x) <= 2026]
        if yrs_d:
            data['death_year'] = yrs_d[0]
        else:
            dy = extract_year(clean_dd)
            if dy and 1920 <= dy <= 2026:
                data['death_year'] = dy

    if not data['birth_year']:
        # Fallback from death_date template: {{death date and age|...|death_y|m|d|birth_y|m|d}}
        ddate_field = raw_fields.get('death_date') or raw_fields.get('ngày mất') or raw_fields.get('ngày chết') or ''
        yrs_in_death = [int(x) for x in re.findall(r'\b(1[89]\d{2}|20\d{2})\b', ddate_field) if 1850 <= int(x) <= 2005]
        if len(yrs_in_death) >= 2:
            data['birth_year'] = yrs_in_death[-1]

    if not data['birth_year']:
        # Fallback to article lead paragraph (strict date patterns, avoid "sinh viên năm 1967")
        lead = wikitext[len(info_raw):len(info_raw) + 2500]
        m_birth_body = (
            re.search(
                r"\bsinh\s+(?:ngày\s+\[?\[?\d{1,2}\s+tháng\s+\d{1,2}\]?\]?\s+năm\s+|tháng\s+\d{1,2}\s+năm\s+|năm\s+)?\[?\[?(1[89]\d{2}|200\d)\]?\]?",
                lead,
                re.IGNORECASE,
            )
            or re.search(r"\((?:[^()\n]{0,45}?)(1[89]\d{2}|200\d)\s*[–—-]", lead)
        )
        if m_birth_body:
            cand_y = int(m_birth_body.group(1))
            if 1850 <= cand_y <= 2005:
                data['birth_year'] = cand_y

    # Hometown / Native place
    ht_field = (raw_fields.get('hometown') or raw_fields.get('quê quán') or 
                raw_fields.get('nguyên quán') or raw_fields.get('nơi sinh') or 
                raw_fields.get('birth_place'))
    if ht_field:
        clean_ht = clean_wikitext(ht_field)
        data['hometown'] = clean_ht
        data['birth_place'] = clean_ht
        
    # Education
    edu_field = raw_fields.get('alma_mater') or raw_fields.get('học vấn') or raw_fields.get('học vị') or raw_fields.get('education')
    if edu_field:
        data['education'] = clean_wikitext(edu_field)
        
    # Parse Offices / Positions across all blocks (main + embedded sub-infoboxes)
    office_indices = [''] + [str(i) for i in range(1, 15)]
    for blk in field_blocks:
        for idx in office_indices:
            off_key = f'office{idx}' if idx else 'office'
            cv_key = f'chức vụ{idx}' if idx else 'chức vụ'
            cv_space = f'chức vụ {idx}' if idx else 'chức vụ'

            raw_office = blk.get(off_key) or blk.get(cv_key) or blk.get(cv_space)
            if not raw_office:
                continue

            office_name = canonicalize_office_name(clean_wikitext(raw_office))
            if not office_name or len(office_name) < 3:
                continue
            if re.search(r'\bphu nhân\b', office_name, re.IGNORECASE):
                continue

            # Term start / end
            t_start = (blk.get(f'term_start{idx}') or blk.get(f'bắt đầu{idx}') or
                       blk.get(f'bắt đầu {idx}') or blk.get(f'date1{idx}'))
            t_end = (blk.get(f'term_end{idx}') or blk.get(f'kết thúc{idx}') or
                     blk.get(f'kết thúc {idx}') or blk.get(f'date2{idx}'))

            s_year = extract_year(clean_wikitext(t_start)) if t_start else None
            e_year = extract_year(clean_wikitext(t_end)) if t_end else None

            # Predecessor & Successor
            pred = (blk.get(f'predecessor{idx}') or blk.get(f'tiền nhiệm{idx}') or
                    blk.get(f'tiền nhiệm {idx}'))
            succ = (blk.get(f'successor{idx}') or blk.get(f'kế nhiệm{idx}') or
                    blk.get(f'kế nhiệm {idx}'))

            pred_links = extract_wiki_links(pred) if pred else []
            succ_links = extract_wiki_links(succ) if succ else []

            clean_pred = clean_wikitext(pred) if pred else None
            clean_succ = clean_wikitext(succ) if succ else None

            # Deputies vs Superiors in infobox (1blankname / 1namedata)
            deputy_names = []
            superior_names = []
            sub_markers = ('phó', 'thứ trưởng', 'trợ lý', 'cấp phó')
            sup_markers = (
                'tổng bí thư', 'chủ tịch nước', 'thủ tướng', 'chủ tịch quốc hội',
                'bí thư', 'chủ tịch', 'bộ trưởng', 'trưởng ban', 'viện trưởng',
                'chánh án', 'tư lệnh', 'giám đốc', 'tổng kiểm toán', 'thống đốc'
            )
            office_low = office_name.lower()
            is_curr_subordinate = any(m in office_low for m in ('phó', 'thứ trưởng', 'thường trực', 'trợ lý'))

            for d_idx in range(1, 5):
                b_name = blk.get(f'{d_idx}blankname{idx}')
                b_data = blk.get(f'{d_idx}namedata{idx}')
                if b_data:
                    links = extract_wiki_links(b_data)
                    b_low = clean_wikitext(b_name).lower() if b_name else ""
                    if any(m in b_low for m in sub_markers):
                        deputy_names.extend(links)
                    elif any(m in b_low for m in sup_markers) and is_curr_subordinate:
                        superior_names.extend(links)

            explicit_dep_data = blk.get(f'danh sách phó{idx}')
            if explicit_dep_data:
                deputy_names.extend(extract_wiki_links(explicit_dep_data))

            data['offices'].append({
                'office': office_name,
                'start_year': s_year,
                'end_year': e_year,
                'predecessor_name': clean_pred,
                'predecessor_links': pred_links,
                'successor_name': clean_succ,
                'successor_links': succ_links,
                'deputies': deputy_names,
                'superiors': superior_names
            })

    return data

def extract_province_from_text(text):
    """Identify which Vietnamese province is referenced in a text snippet (case-sensitive for proper nouns)."""
    if not text:
        return None
    for prov in PROVINCES:
        pattern = r'\b' + re.escape(prov) + r'\b'
        if re.search(pattern, text):
            return PROVINCE_CANONICAL.get(prov, prov)
    return None

def extract_central_org_from_text(text):
    """Identify central party or government agency referenced in a text snippet."""
    if not text:
        return None
    for org in CENTRAL_AGENCIES:
        if org.lower() in text.lower():
            return org
    return None
