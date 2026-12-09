# fetch_cohort.R
# Download one cohort from curatedMetagenomicData and write the three input
# files used by the protocol (one abundance table per body site plus labels).
#
# Usage:  Rscript fetch_cohort.R <study> <label_column> <positive_value> <output_prefix> [oral_subsite]
# Example (Ferretti et al. 2018, adult = 1, newborn = 0):
#   Rscript fetch_cohort.R FerrettiP_2018 age_category adult ferretti
# Example (Brito et al. 2016, female = 1, male = 0):
#   Rscript fetch_cohort.R BritoIL_2016 gender female brito
# Optional 5th argument keeps one oral subsite only (HMP_2012 samples several):
#   Rscript fetch_cohort.R HMP_2012 gender female hmp tongue_dorsum
#
# Requires R >= 4.3 with Bioconductor packages curatedMetagenomicData and
# SummarizedExperiment (see README for installation).

args <- commandArgs(trailingOnly = TRUE)
study <- args[1]; label_col <- args[2]; positive <- args[3]; prefix <- args[4]
oral_subsite <- if (length(args) >= 5) args[5] else NULL

suppressMessages(library(curatedMetagenomicData))
suppressMessages(library(SummarizedExperiment))

# 1. Download species-level relative abundances (a TreeSummarizedExperiment)
res <- curatedMetagenomicData(paste0(study, ".relative_abundance"), dryrun = FALSE)
tse <- res[[1]]

# 2. Extract the abundance matrix (samples as rows) and the sample metadata
abundance <- as.data.frame(t(assay(tse)))
meta <- as.data.frame(colData(tse))
abundance$sample_id <- rownames(abundance)
meta$sample_id <- rownames(meta)

# 3. Keep stool and oral cavity samples; one sample per subject and site;
#    keep only subjects that have both sites
meta <- meta[meta$body_site %in% c("stool", "oralcavity"), ]
if (!is.null(oral_subsite)) {
  meta <- meta[meta$body_site == "stool" | meta$body_subsite == oral_subsite, ]
}
meta <- meta[order(meta$sample_id), ]
meta <- meta[!duplicated(meta[, c("subject_id", "body_site")]), ]
n_sites <- tapply(meta$body_site, meta$subject_id, function(x) length(unique(x)))
meta <- meta[meta$subject_id %in% names(n_sites)[n_sites == 2], ]

# 4. Split by site; rows = subjects (subject_id), columns = taxa, same subject order
subjects <- sort(unique(meta$subject_id))
site_table <- function(site) {
  m <- meta[meta$body_site == site, ]
  m <- m[match(subjects, m$subject_id), ]
  tab <- abundance[match(m$sample_id, abundance$sample_id), setdiff(names(abundance), "sample_id")]
  tab <- cbind(subject_id = m$subject_id, tab)
  tab
}
stool <- site_table("stool"); oral <- site_table("oralcavity")
labels <- data.frame(subject_id = subjects,
                     label = as.integer(tolower(as.character(
                       meta[meta$body_site == "stool", ][match(subjects, meta[meta$body_site == "stool", "subject_id"]), label_col])) == tolower(positive)))

# 5. Write the files, plus a manifest of the exact samples used
write.csv(stool,  paste0(prefix, "_stool_abundance.csv"), row.names = FALSE)
write.csv(oral,   paste0(prefix, "_oral_abundance.csv"),  row.names = FALSE)
write.csv(labels, paste0(prefix, "_labels.csv"),          row.names = FALSE)
keep <- intersect(c("subject_id", "sample_id", "body_site", "body_subsite", label_col,
                    "PMID", "NCBI_accession", "sequencing_platform"), names(meta))
write.csv(meta[, keep], paste0(prefix, "_sample_manifest.csv"), row.names = FALSE)
cat("Wrote", length(subjects), "subjects (", sum(labels$label), "positive ) to files starting with", prefix, "\n")
