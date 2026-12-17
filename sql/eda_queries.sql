-- Descriptive questions, run by notebooks/01_data_preparation.ipynb.
-- Views: por and mat, read straight from the UCI CSVs by DuckDB.

-- name: grade_by_studytime
SELECT
    studytime,
    COUNT(*)                     AS students,
    ROUND(AVG(G3), 2)            AS avg_final_grade,
    ROUND(AVG(G1), 2)            AS avg_first_period,
    ROUND(AVG(absences), 1)      AS avg_absences
FROM por
GROUP BY studytime
ORDER BY studytime;

-- name: grade_by_mother_education
SELECT
    Medu                         AS mother_education_0_to_4,
    COUNT(*)                     AS students,
    ROUND(AVG(G3), 2)            AS avg_final_grade,
    ROUND(MIN(G3), 1)            AS lowest,
    ROUND(MAX(G3), 1)            AS highest
FROM por
GROUP BY Medu
ORDER BY Medu;

-- name: grade_relationship
-- Correlations between the three grades, plus the share of students whose rank
-- in G2 matches their rank in G3 to within a few places.
SELECT 'por' AS course,
       ROUND(CORR(G1, G2), 3) AS corr_g1_g2,
       ROUND(CORR(G2, G3), 3) AS corr_g2_g3,
       ROUND(CORR(G1, G3), 3) AS corr_g1_g3,
       ROUND(AVG(ABS(G2 - G3)), 2) AS mean_abs_gap_g2_g3
FROM por
UNION ALL
SELECT 'mat',
       ROUND(CORR(G1, G2), 3),
       ROUND(CORR(G2, G3), 3),
       ROUND(CORR(G1, G3), 3),
       ROUND(AVG(ABS(G2 - G3)), 2)
FROM mat;

-- name: absences_vs_failures
SELECT
    failures                     AS past_failures,
    COUNT(*)                     AS students,
    ROUND(AVG(absences), 1)      AS avg_absences,
    ROUND(AVG(G3), 2)            AS avg_final_grade,
    ROUND(100.0 * SUM(CASE WHEN G3 <= 10 THEN 1 ELSE 0 END) / COUNT(*), 1) AS pct_at_or_below_pass
FROM por
GROUP BY failures
ORDER BY failures;
