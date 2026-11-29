import os
import re
import glob
import pandas as pd
import numpy as np
from Bio import SeqIO

BASE_DIR = r"E:\ResearchData\temp\XH608series_breseq"

REF_GBK_BY_STRAIN = {
    "8": os.path.join(BASE_DIR, "P0_reference.gbk"),
    "9": os.path.join(BASE_DIR, "XH609_mc.draft.gbk"),
    "15": os.path.join(BASE_DIR, "XH609_mc.draft.gbk"),
    "31": os.path.join(BASE_DIR, "XH609_mc.draft.gbk"),
}

PASSAGES = [5, 9, 11, 13, 15]

WT_STRAIN = "8"
PRIMARY_MUT = "9"
SUPPORT_MUT = "15"
NEGATIVE_MUT = "31"

EARLY_MAX = 10
LATE_HIGH = 50
STRONG_LATE = 80
MIN_DELTA = 30
BACKGROUND_DELTA_MAX = 15

KNOWN_AMINOGLYCOSIDE_GENES = [
    "aac", "aad", "ant", "aph",
    "rpsL", "rrs", "gidB", "rsmG", "rsmH", "ksgA",
    "adeA", "adeB", "adeC", "adeR", "adeS",
    "adeI", "adeJ", "adeK",
    "adeF", "adeG", "adeH", "adeL", "adeN",
    "ompA", "carO"
]

KEYWORDS = [
    "aminoglycoside", "aac", "aph", "aad", "ant",
    "gentamicin", "kanamycin", "amikacin",
    "rpsl", "rrs", "ribosomal", "rlud", "pseudouridine",
    "efflux", "ade", "transporter",
    "two-component", "sensor", "response regulator",
    "membrane", "porin", "omp", "caro"
]


def parse_sample_name(folder):
    m = re.match(r"P(\d+)\.(\d+)\.(\d+)_output$", folder)
    if not m:
        return None
    return {
        "passage": int(m.group(1)),
        "strain": m.group(2),
        "replicate": m.group(3),
        "sample": folder.replace("_output", "")
    }


def parse_attrs(fields):
    out = {}
    for x in fields:
        if "=" in x:
            k, v = x.split("=", 1)
            out[k] = v
    return out


def get_frequency(attrs):
    for k in ["frequency", "freq", "polymorphism_frequency"]:
        if k in attrs:
            v = attrs[k].replace("%", "")
            try:
                f = float(v)
                return f * 100 if f <= 1 else f
            except ValueError:
                pass
    return 100.0


def get_qualifier(feature, key):
    v = feature.qualifiers.get(key, [""])
    return ";".join(v) if isinstance(v, list) else str(v)


def load_gbk_features(gbk):
    rows = []
    if not os.path.exists(gbk):
        print("WARNING missing GBK:", gbk)
        return pd.DataFrame()

    with open(gbk, "r", encoding="utf-8", errors="ignore") as handle:
        for record in SeqIO.parse(handle, "genbank"):
            ids = {record.id, record.name, record.description.split()[0]}
            for f in record.features:
                if f.type not in ["CDS", "gene", "rRNA", "tRNA", "tmRNA", "ncRNA"]:
                    continue
                gene = get_qualifier(f, "gene")
                locus = get_qualifier(f, "locus_tag")
                product = get_qualifier(f, "product")
                if not gene:
                    gene = locus if locus else "unknown_gene"
                rows.append({
                    "seq_id": record.id,
                    "seq_id_candidates": "|".join(sorted(ids)),
                    "start": int(f.location.start) + 1,
                    "end": int(f.location.end),
                    "feature_type": f.type,
                    "gene": gene,
                    "locus_tag": locus,
                    "product": product
                })
    return pd.DataFrame(rows)


def map_position(seq_id, pos, features):
    try:
        pos = int(pos)
    except Exception:
        return "unmapped", "unknown_gene", "", "", "", ""

    if features.empty:
        return "no_gbk", "unknown_gene", "", "", "", ""

    sub = features[features["seq_id"] == str(seq_id)]
    if sub.empty:
        sub = features[features["seq_id_candidates"].astype(str).str.contains(str(seq_id), regex=False, na=False)]
    if sub.empty:
        sub = features

    hit = sub[(sub["start"] <= pos) & (sub["end"] >= pos)].copy()
    if not hit.empty:
        priority = {"CDS": 0, "gene": 1, "rRNA": 2, "tRNA": 3, "tmRNA": 4, "ncRNA": 5}
        hit["p"] = hit["feature_type"].map(priority).fillna(9)
        r = hit.sort_values("p").iloc[0]
        return "within_feature", r["gene"], r["locus_tag"], r["product"], r["feature_type"], 0

    sub = sub.copy()
    sub["distance"] = sub.apply(lambda r: min(abs(pos - int(r["start"])), abs(pos - int(r["end"]))), axis=1)
    r = sub.sort_values("distance").iloc[0]
    return "intergenic_nearest", r["gene"], r["locus_tag"], r["product"], r["feature_type"], r["distance"]


def extract_alt(mut_type, fields, attrs):
    for k in ["new_seq", "new_base", "minor_base"]:
        if k in attrs and attrs[k]:
            return attrs[k]
    if mut_type == "SNP" and len(fields) >= 6:
        return fields[5]
    if mut_type in ["INS", "SUB", "DEL"] and len(fields) >= 6:
        return fields[5]
    return ""


def parse_gd(gd, info, features):
    rows = []
    with open(gd, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            fields = line.split("\t")
            mut_type = fields[0]

            if mut_type == "RA":
                continue

            if mut_type not in ["SNP", "SUB", "DEL", "INS", "MOB", "AMP", "INV", "CON", "MC", "JC"]:
                continue

            if len(fields) < 5:
                continue

            attrs = parse_attrs(fields[5:])
            seq_id = fields[3]
            pos = fields[4]
            alt = extract_alt(mut_type, fields, attrs)
            freq = get_frequency(attrs)

            region, gene, locus, product, ftype, dist = map_position(seq_id, pos, features)

            mutation_key = f"{mut_type}|S{info['strain']}|{seq_id}|{pos}|{alt}"

            rows.append({
                "sample": info["sample"],
                "passage": info["passage"],
                "strain": info["strain"],
                "replicate": info["replicate"],
                "mutation_key": mutation_key,
                "mut_type": mut_type,
                "seq_id": seq_id,
                "position": pos,
                "alt_base": alt,
                "frequency": freq,
                "mapped_region": region,
                "mapped_gene": gene,
                "mapped_locus_tag": locus,
                "mapped_product": product,
                "mapped_feature_type": ftype,
                "distance_to_gene": dist,
                "raw_gd_line": line
            })
    return rows


def mean_freq(df, key, strain, passage):
    sub = df[(df["mutation_key"] == key) & (df["strain"] == strain) & (df["passage"] == passage)]
    if sub.empty:
        return 0.0
    return float(sub["frequency"].max())


def dynamic_score(vals):
    vals = np.array(vals, dtype=float)
    if vals.max() - vals.min() <= BACKGROUND_DELTA_MAX:
        return 0, "non_dynamic_background"

    score = 0
    if vals[0] <= EARLY_MAX:
        score += 3
    if vals[-1] >= LATE_HIGH:
        score += 4
    if vals[-1] >= STRONG_LATE:
        score += 3
    if vals[-1] - vals[0] >= MIN_DELTA:
        score += 5
    if sum(vals[i+1] >= vals[i] for i in range(len(vals)-1)) >= 3:
        score += 2
    if vals[0] <= 10 and vals[1] <= 10 and vals[2] <= 10 and vals[3] >= 10 and vals[4] >= 50:
        score += 5
    return score, "dynamic"


def keyword_hits(gene, product):
    text = f"{gene} {product}".lower()
    return ",".join([k for k in KEYWORDS if k in text])


def make_unfiltered_gene_summary(all_df):
    rows = []
    for gene, sub in all_df.groupby("mapped_gene"):
        row = {
            "mapped_gene": gene,
            "mapped_locus_tag": "; ".join(sorted(set(sub["mapped_locus_tag"].dropna().astype(str)))),
            "mapped_product": "; ".join(sorted(set(sub["mapped_product"].dropna().astype(str)))),
            "mutation_count": sub["mutation_key"].nunique(),
            "max_frequency_overall": sub["frequency"].max(),
        }
        for strain, label in [("8", "S8_WT"), ("9", "S9_PrimaryMut"), ("15", "S15_SupportMut"), ("31", "S31_NegativeMut")]:
            for p in PASSAGES:
                tmp = sub[(sub["strain"] == strain) & (sub["passage"] == p)]
                row[f"{label}_P{p}"] = float(tmp["frequency"].max()) if not tmp.empty else 0.0
        rows.append(row)
    return pd.DataFrame(rows).sort_values("max_frequency_overall", ascending=False)


def make_candidate_mutation_ranking(all_df):
    rows = []
    for key in sorted(all_df["mutation_key"].unique()):
        sub0 = all_df[all_df["mutation_key"] == key].iloc[0]
        strain = str(sub0["strain"])

        wt = [mean_freq(all_df, key, "8", p) for p in PASSAGES]
        s9 = [mean_freq(all_df, key, "9", p) for p in PASSAGES]
        s15 = [mean_freq(all_df, key, "15", p) for p in PASSAGES]
        s31 = [mean_freq(all_df, key, "31", p) for p in PASSAGES]

        if strain == PRIMARY_MUT:
            ds, status = dynamic_score(s9)
            score = ds * 2
            if status == "dynamic":
                score += 5
            if s9[-1] >= LATE_HIGH:
                score += 5
            if s9[-1] >= STRONG_LATE:
                score += 3
            if s9[-1] - s9[0] >= MIN_DELTA:
                score += 4
        else:
            score = 0
            status = "not_primary_lineage"

        rep9 = 0
        if strain == PRIMARY_MUT:
            for rep in ["1", "2", "3"]:
                q = all_df[
                    (all_df["mutation_key"] == key) &
                    (all_df["strain"] == "9") &
                    (all_df["replicate"] == rep) &
                    (all_df["passage"] == 15) &
                    (all_df["frequency"] >= LATE_HIGH)
                ]
                if not q.empty:
                    rep9 += 1
            score += rep9 * 2

        hits = keyword_hits(sub0["mapped_gene"], sub0["mapped_product"])
        if hits:
            score += 3

        priority = "High" if score >= 25 else ("Medium" if score >= 16 else ("Low" if score >= 10 else "Background"))

        rows.append({
            "mutation_key": key,
            "candidate_score": score,
            "priority": priority,
            "S9_dynamic_status": status,
            "mapped_gene": sub0["mapped_gene"],
            "mapped_locus_tag": sub0["mapped_locus_tag"],
            "mapped_product": sub0["mapped_product"],
            "mut_type": sub0["mut_type"],
            "strain_of_mutation": strain,
            "seq_id": sub0["seq_id"],
            "position": sub0["position"],
            "alt_base": sub0["alt_base"],
            "resistance_keyword_hits": hits,
            "S8_WT_P5": wt[0], "S8_WT_P9": wt[1], "S8_WT_P11": wt[2], "S8_WT_P13": wt[3], "S8_WT_P15": wt[4],
            "S9_PrimaryMut_P5": s9[0], "S9_PrimaryMut_P9": s9[1], "S9_PrimaryMut_P11": s9[2], "S9_PrimaryMut_P13": s9[3], "S9_PrimaryMut_P15": s9[4],
            "S9_delta_P15_minus_P5": s9[-1] - s9[0],
            "S15_SupportMut_P5": s15[0], "S15_SupportMut_P9": s15[1], "S15_SupportMut_P11": s15[2], "S15_SupportMut_P13": s15[3], "S15_SupportMut_P15": s15[4],
            "S31_NegativeMut_P5": s31[0], "S31_NegativeMut_P9": s31[1], "S31_NegativeMut_P11": s31[2], "S31_NegativeMut_P13": s31[3], "S31_NegativeMut_P15": s31[4],
            "S9_replicates_high_at_P15": rep9,
            "raw_gd_line": sub0["raw_gd_line"]
        })

    return pd.DataFrame(rows).sort_values(["candidate_score", "S9_PrimaryMut_P15", "S9_delta_P15_minus_P5"], ascending=False)


def make_candidate_gene_ranking(mut_rank):
    gene = (
        mut_rank
        .groupby(["mapped_gene", "mapped_locus_tag", "mapped_product"])
        .agg(
            max_candidate_score=("candidate_score", "max"),
            candidate_mutation_count=("mutation_key", "count"),
            high_or_medium_mutation_count=("priority", lambda x: sum(i in ["High", "Medium"] for i in x)),
            max_S9_P15=("S9_PrimaryMut_P15", "max"),
            max_S9_delta=("S9_delta_P15_minus_P5", "max"),
            max_S9_replicates_high_at_P15=("S9_replicates_high_at_P15", "max"),
            resistance_keyword_hits=("resistance_keyword_hits", lambda x: ",".join(sorted(set(",".join(x).split(",")))))
        )
        .reset_index()
    )
    gene["priority"] = gene["max_candidate_score"].apply(lambda s: "High" if s >= 25 else ("Medium" if s >= 16 else ("Low" if s >= 10 else "Background")))
    return gene.sort_values(["max_candidate_score", "max_S9_P15", "max_S9_delta"], ascending=False)


def make_known_resistance_report(all_gene, cand_gene):
    rows = []
    for g in KNOWN_AMINOGLYCOSIDE_GENES:
        mask = (
            all_gene["mapped_gene"].astype(str).str.lower().str.contains(g.lower(), regex=False) |
            all_gene["mapped_locus_tag"].astype(str).str.lower().str.contains(g.lower(), regex=False) |
            all_gene["mapped_product"].astype(str).str.lower().str.contains(g.lower(), regex=False)
        )
        sub = all_gene[mask]

        cmask = (
            cand_gene["mapped_gene"].astype(str).str.lower().str.contains(g.lower(), regex=False) |
            cand_gene["mapped_locus_tag"].astype(str).str.lower().str.contains(g.lower(), regex=False) |
            cand_gene["mapped_product"].astype(str).str.lower().str.contains(g.lower(), regex=False)
        )
        csub = cand_gene[cmask]

        rows.append({
            "known_gene_or_family": g,
            "detected_any_mutation": "Yes" if (not sub.empty and sub["max_frequency_overall"].max() > 0) else "No",
            "max_frequency_overall": 0 if sub.empty else sub["max_frequency_overall"].max(),
            "matched_genes_unfiltered": "" if sub.empty else "; ".join(sorted(set(sub["mapped_gene"].astype(str)))),
            "entered_candidate_ranking": "Yes" if (not csub.empty and csub["priority"].isin(["High", "Medium", "Low"]).any()) else "No",
            "candidate_priority": "" if csub.empty else "; ".join(sorted(set(csub["priority"].astype(str)))),
        })
    return pd.DataFrame(rows)


def main():
    print("Loading references...")
    refs = {}
    for strain, gbk in REF_GBK_BY_STRAIN.items():
        refs[strain] = load_gbk_features(gbk)
        print(strain, len(refs[strain]), gbk)

    all_rows = []
    for folder in sorted(glob.glob(os.path.join(BASE_DIR, "*_output"))):
        name = os.path.basename(folder)
        info = parse_sample_name(name)
        if info is None:
            continue
        gd = os.path.join(folder, "output.gd")
        if not os.path.exists(gd):
            continue
        all_rows.extend(parse_gd(gd, info, refs.get(info["strain"], pd.DataFrame())))

    all_raw = pd.DataFrame(all_rows)
    if all_raw.empty:
        raise RuntimeError("No mutations parsed.")

    all_annot = all_raw.copy()

    all_gene = make_unfiltered_gene_summary(all_annot)
    cand_mut = make_candidate_mutation_ranking(all_annot)
    cand_gene = make_candidate_gene_ranking(cand_mut)
    known_report = make_known_resistance_report(all_gene, cand_gene)

    out_xlsx = os.path.join(BASE_DIR, "v8_breseq_full_catalog_and_candidates.xlsx")

    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
        all_raw.to_excel(writer, sheet_name="all_mutations_raw", index=False)
        all_annot.to_excel(writer, sheet_name="all_mutations_annotated", index=False)
        all_gene.to_excel(writer, sheet_name="all_gene_summary_unfiltered", index=False)
        known_report.to_excel(writer, sheet_name="known_resistance_gene_report", index=False)
        cand_mut.to_excel(writer, sheet_name="mutation_candidate_ranking", index=False)
        cand_gene.to_excel(writer, sheet_name="gene_candidate_ranking", index=False)

    all_raw.to_csv(os.path.join(BASE_DIR, "v8_all_mutations_raw.tsv"), sep="\t", index=False)
    all_gene.to_csv(os.path.join(BASE_DIR, "v8_all_gene_summary_unfiltered.tsv"), sep="\t", index=False)
    known_report.to_csv(os.path.join(BASE_DIR, "v8_known_resistance_gene_report.tsv"), sep="\t", index=False)
    cand_mut.to_csv(os.path.join(BASE_DIR, "v8_mutation_candidate_ranking.tsv"), sep="\t", index=False)
    cand_gene.to_csv(os.path.join(BASE_DIR, "v8_gene_candidate_ranking.tsv"), sep="\t", index=False)

    print("Finished V8.")
    print("Excel:", out_xlsx)
    print("Total raw mutation records:", len(all_raw))
    print("Unfiltered genes:", len(all_gene))
    print("Candidate mutations:", len(cand_mut))
    print("Candidate genes:", len(cand_gene))


if __name__ == "__main__":
    main()