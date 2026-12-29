# run replicate.py first
library(RDHonest)

# load the sample
d <- read.csv("analysis_sample.csv")
d$R <- d$S - 74.5
d$cl <- as.integer(factor(d$title))

# print one interval
print_ci <- function(label, r) {
  k <- r$coefficients
  cat(sprintf(
    "%-20s estimate %6.3f  M %.3f  CI [%.2f, %.2f]  excludes above %.0f%%\n",
    label, k$estimate, k$M, k$conf.low, k$conf.high,
    100 * (exp(k$conf.high) - 1)
  ))
}

# honest interval with fixed effects
r1 <- RDHonest(
  lnY ~ R | factor(Platform) + factor(year) + factor(Genre),
  data = d, h = 5, kern = "triangular",
  clusterid = cl, se.method = "EHW"
)
print_ci("With fixed effects", r1)

# honest interval without fixed effects
r2 <- RDHonest(
  lnY ~ R,
  data = d, h = 5, kern = "triangular",
  clusterid = cl, se.method = "EHW"
)
print_ci("No fixed effects", r2)
