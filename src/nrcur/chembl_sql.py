from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Iterable


def find_sqlite_files(root: Path) -> list[Path]:
    pats = ["*.db", "*.sqlite", "*.sqlite3"]
    files: list[Path] = []
    for pat in pats:
        files.extend(root.rglob(pat))
    return sorted(set(files))


def table_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    cur = conn.execute(f"PRAGMA table_info({table})")
    return {row[1].lower() for row in cur.fetchall()}


def has_table(conn: sqlite3.Connection, table: str) -> bool:
    cur = conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND lower(name)=lower(?)", (table,))
    return cur.fetchone() is not None


def require_tables(conn: sqlite3.Connection, tables: Iterable[str]) -> None:
    missing = [t for t in tables if not has_table(conn, t)]
    if missing:
        raise RuntimeError(f"missing ChEMBL tables: {missing}")


def chembl_core_sql(
    conn: sqlite3.Connection,
    *,
    require_direct_relationship: bool = True,
    require_literature_source: bool = True,
) -> str:
    require_tables(
        conn,
        [
            "activities",
            "assays",
            "target_dictionary",
            "molecule_dictionary",
            "compound_structures",
            "docs",
        ],
    )
    activities_cols = table_columns(conn, "activities")
    assays_cols = table_columns(conn, "assays")
    docs_cols = table_columns(conn, "docs")
    mol_hierarchy = has_table(conn, "molecule_hierarchy")

    assay_relation_col = "a.relationship_type" if "relationship_type" in assays_cols else "NULL"
    assay_relation_filter = (
        "AND a.relationship_type = 'D'" if require_direct_relationship and "relationship_type" in assays_cols else ""
    )
    assay_desc_col = "a.description" if "description" in assays_cols else "NULL"
    assay_doc_join = "COALESCE(act.doc_id, a.doc_id)" if "doc_id" in assays_cols else "act.doc_id"
    doc_year_col = "d.year" if "year" in docs_cols else "NULL"
    doc_chembl_col = "d.chembl_id" if "chembl_id" in docs_cols else "NULL"
    src_id_col = "act.src_id" if "src_id" in activities_cols else "NULL"
    record_id_col = "act.record_id" if "record_id" in activities_cols else "NULL"
    literature_filter = "AND act.src_id = 1" if require_literature_source and "src_id" in activities_cols else ""
    parent_expr = "COALESCE(mh.parent_molregno, md.molregno)" if mol_hierarchy else "md.molregno"
    hierarchy_join = "LEFT JOIN molecule_hierarchy mh ON md.molregno = mh.molregno" if mol_hierarchy else ""

    return f"""
    SELECT
      act.activity_id,
      {record_id_col} AS record_id,
      md.chembl_id AS molecule_chembl_id,
      {parent_expr} AS parent_molregno,
      cs.canonical_smiles,
      a.chembl_id AS assay_chembl_id,
      a.assay_type,
      {assay_relation_col} AS assay_relationship_type,
      {assay_desc_col} AS assay_description,
      td.chembl_id AS target_chembl_id,
      td.pref_name AS target_pref_name,
      td.organism,
      td.target_type,
      a.confidence_score,
      act.standard_type,
      act.standard_relation,
      act.standard_value,
      act.standard_units,
      act.pchembl_value,
      {doc_year_col} AS document_year,
      {doc_chembl_col} AS document_chembl_id,
      {src_id_col} AS src_id
    FROM activities act
    JOIN assays a ON act.assay_id = a.assay_id
    JOIN target_dictionary td ON a.tid = td.tid
    JOIN molecule_dictionary md ON act.molregno = md.molregno
    JOIN compound_structures cs ON md.molregno = cs.molregno
    JOIN docs d ON {assay_doc_join} = d.doc_id
    {hierarchy_join}
    WHERE td.organism = 'Homo sapiens'
      AND td.target_type = 'SINGLE PROTEIN'
      AND a.assay_type = 'B'
      AND a.confidence_score = 9
      {assay_relation_filter}
      {literature_filter}
      AND act.standard_type IN ('Ki', 'IC50')
      AND act.standard_units = 'nM'
      AND act.standard_relation IN ('=', '<', '>', '<=', '>=')
      AND act.standard_value IS NOT NULL
      AND act.standard_value > 0
      AND cs.canonical_smiles IS NOT NULL
      AND {doc_year_col} BETWEEN 2000 AND 2025
    """
