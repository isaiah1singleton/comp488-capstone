# Labeling Rubric Scaffold

Each paragraph receives **two independent labels**. Anchors come from SEC
Release 33-11216.

## Axis 1 — Content Category (single-label, mutually exclusive)

| code | label | description |
|---|---|---|
| RM-PROC  | Risk management process | Item 1C(b)(1): processes for assessing, identifying, managing material risks from cyber threats. |
| RM-INTEG | Integration with ERM      | Item 1C(b)(1)(i): integration into overall risk management program. |
| RM-3P    | Third-party engagement    | Item 1C(b)(1)(ii): assessors, consultants, auditors, other third parties. |
| RM-VEND  | Supply chain / vendor risk | Item 1C(b)(1)(iii): oversight of third-party service provider risks. |
| IMPACT   | Prior incident impact     | Item 1C(b)(2): material effects from risks or prior incidents. |
| GOV-BRD  | Board oversight           | Item 1C(c)(1): board oversight, relevant committees. |
| GOV-MGT  | Management role/expertise | Item 1C(c)(2): management positions, expertise, reporting to board. |
| INC-FACT | Incident — facts          | 8-K Item 1.05: nature, scope, timing of a material incident. |
| INC-IMPACT | Incident — material impact | 8-K Item 1.05: material impact or reasonably likely impact. |
| BOILER   | Generic / boilerplate     | Generic cyber language without company-specific content. |
| OTHER    | Other                     | On-topic but not fitting above. |

## Axis 2 — Disclosure Specificity (ordinal, 0–3)

| score | label | anchor |
|---|---|---|
| 0 | Non-informative | Restates rule language or generic platitudes; no company-specific content. |
| 1 | Low specificity | Company-specific but vague; no named roles, frameworks, frequencies, or metrics. |
| 2 | Moderate        | Names at least one of: framework (NIST CSF, ISO 27001), role/committee, cadence, or external assessor. |
| 3 | High specificity | Multiple concrete elements AND/OR quantitative detail: dates, dollar amounts, incident facts, named systems, scoped impact. |

**Scope-adjustment**: a small company can earn a 3 with less absolute detail
than a mega-cap. Score relative to what a reasonable investor in *that*
company would expect.

## Protocol
1. Read the paragraph in the context of `item` (1C vs 1.05).
2. Assign content category first, then specificity.
3. Double-blind: two annotators per item; adjudicate disagreements.
4. Target Cohen's kappa ≥ 0.70 on content, weighted kappa ≥ 0.75 on specificity.
