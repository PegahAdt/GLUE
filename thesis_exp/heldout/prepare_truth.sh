#!/bin/bash
# Prepare external truth (pcHi-C Javierre 2016, GTEx v8 whole-blood eQTL) exactly as upstream
# data/hic/Javierre-2016/preprocess.sh and data/eqtl/GTEx-v8/preprocess.sh do, but only the files
# experiments/RegInf/s01_preprocessing.py reads. Downloads (verified MD5) live in $DL.
# Deviation: PCHiC_peak_matrix_cutoff5 comes from the authors' OSF deposit (osf.io/63hh4) instead of
# the Cell supplement (DATA_S1.zip; ars.els-cdn.com returns HTTP 403 to scripted downloads).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/env.sh"
module load kent_tools/486
DL=${HELDOUT_OUT}/downloads
OUT=${HELDOUT_OUT}/truth
mkdir -p "$OUT/hic/Human_hg38" "$OUT/eqtl/bed"
cd "$OUT/hic"
tar xzf "$DL/hic/human_PCHiC_hg19_HindIII_design.tar.gz" Human_hg19/Digest_Human_HindIII.rmap Human_hg19/Digest_Human_HindIII_baits_e75_ID.baitmap
zcat "$DL/hic/PCHiC_peak_matrix_cutoff5.txt.gz" > PCHiC_peak_matrix_cutoff5.tsv
awk '{print "chr" $0}' Human_hg19/Digest_Human_HindIII.rmap | liftOver /dev/stdin "$DL/genome/hg19ToHg38.over.chain.gz" Human_hg38/Digest_Human_HindIII.rmap Human_hg38/Digest_Human_HindIII.unmapped
awk '{print "chr" $0}' Human_hg19/Digest_Human_HindIII_baits_e75_ID.baitmap | liftOver /dev/stdin "$DL/genome/hg19ToHg38.over.chain.gz" Human_hg38/Digest_Human_HindIII_baits_e75_ID.baitmap Human_hg38/Digest_Human_HindIII_baits_e75_ID.unmapped
cd "$OUT/eqtl"
tar xf "$DL/eqtl/GTEx_Analysis_v8_eQTL.tar" GTEx_Analysis_v8_eQTL/Whole_Blood.v8.egenes.txt.gz GTEx_Analysis_v8_eQTL/Whole_Blood.v8.signif_variant_gene_pairs.txt.gz
python "$HERE/../../data/eqtl/GTEx-v8/extract_bed.py" -i GTEx_Analysis_v8_eQTL/Whole_Blood.v8.signif_variant_gene_pairs.txt.gz -o bed/tmp.bed.gz
zcat bed/tmp.bed.gz | sort -k1,1 -k2,2n | gzip > bed/Whole_Blood.v8.signif_variant_gene_pairs.bed.gz
rm bed/tmp.bed.gz
wc -l "$OUT"/hic/Human_hg38/* ; zcat bed/Whole_Blood.v8.signif_variant_gene_pairs.bed.gz | wc -l
