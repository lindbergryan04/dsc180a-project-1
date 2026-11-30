# Q1 project assignment: requirements

Sources, read on 2026-11-29:

- Quarter 1 Project page: <https://dsc-capstone.org/2026-27/assignments/projects/q1/>
- Syllabus, Quarter 1 "Assignments and Grades" and "General Rubric": <https://dsc-capstone.org/2026-27/syllabus#general-rubric>
- The course LaTeX template on Overleaf: <https://www.overleaf.com/read/swwcqhtsdwbg#80379d>. A copy is in `quarter_2_proposal/DSC_Capstone_LaTeX_Template/`. Its two style files are byte-identical to `quarter_1_report/style/`.

This file restates those requirements in our own words. It is not a copy of the pages. Where this file and a page disagree, the page is correct. The last section lists places where the pages contradict themselves or each other.

## Overview

| Item | Value |
| --- | --- |
| Parts | Report (graded by the mentor) and code (graded by the methodology TA) |
| Weight | 50% of the DSC 180A grade: 35% report, 15% code. Each includes its checkpoint |
| Checkpoint due | Friday, Nov 6 (Week 6) |
| Final due | Friday, Dec 4 (Week 10, the last week of classes) |
| Where | Gradescope, for the checkpoint and the final submission of both parts |
| Group size | 1 to 4 people. Whether groups are used is up to the mentor |

- A group submits once on Gradescope, as a group. If several members submit separately, the team is penalized.
- The syllabus marks the Q1 Project details as tentative until the course announces them on Piazza. Check Piazza for any change.

## What the project is

The project is a guided piece of work in the domain, chosen with the mentor, such as a paper replication. At the end of the quarter the team writes it up as a report that follows the conventions of research papers in the field.

The page says the work should do more than paraphrase the papers studied:

- The report describes the team's own work. It is not a summary of the wider research in the papers.
- The team's data will probably differ from the papers' data.
- The team's conclusions can differ from the papers'. The report states the conclusions from the team's own data and methods and explains any disagreement with the papers.
- The code follows good data science software practice.

## Report

### Format

- Submit a PDF on Gradescope.
- The final report must be written in LaTeX with the course template on Overleaf (link above).
- The template and the methodology lessons suggest headings. The mentor has the final say on how the report is organized.

### Purpose

The page lists six aims for the report:

1. Learn the area in detail, including how researchers in it reach a rigorous conclusion.
2. Learn to present technical ideas by modeling the report on finished work in the field.
3. Use and critique existing methods and conclusions to find improvements for the Q2 project.
4. Write a literature review, inside the introduction, that the Q2 project can build on.
5. Practice with report tools such as LaTeX, Markdown, and Jupyter notebooks.
6. Write code alongside the report that can be reused in Q2.

### Contribution statement

Groups also submit a contribution statement, a separate Gradescope assignment released near the end of the quarter. Each member gives a percentage estimate of every member's share of the work. If the team's statements disagree, the instructor interviews the members and sets individual grades.

### Report checkpoint

The checkpoint was the title, abstract, and introduction. The introduction had three parts: an opening paragraph, a literature review covering prior work, and a description of the data. It should summarize the problem, say why it matters, and include anything the mentor asked for.

## Code

- The code must be in a public GitHub repository.
- The main requirement is reproducibility. A `README.md` in the repository must explain how someone else runs the code. It must cover:
  - how to get the data and where to put it;
  - the software dependencies (the course covers `conda` environments and Docker in Lesson 8);
  - the commands that reproduce the results (the methodology lessons cover build scripts).
- The TA reviews the code's structure at the Week 5 and Week 9/10 TA check-ins.
- Code checkpoint: a link to the GitHub repository with the code written so far.

## What the template's own instructions say

The template's `report.tex` has instructions in blue text. In summary:

- Copy the Overleaf project to use it, and share the copy with group members.
- Delete or comment out every blue instruction. The submitted PDF must contain no blue text.
- The template is mainly for style. Add or remove headings as needed, in agreement with the mentor. Methodology Lesson 4, "Anatomy of a Scientific Paper", gives guidance on headings.
- The Q1 report includes an abstract and a link to the code. It does not link a website.
- The template's layout, in order:
  - title, then authors with a UCSD email under each name and the mentor listed last;
  - `\maketitle`, the abstract, and a centered link block;
  - `\maketoc` (a table of contents), then `\clearpage`;
  - main sections: Introduction, Methods, Results, Discussion, Conclusion;
  - `\makereference`, with entries in `reference.bib` and the `style/dsc180bibstyle` bibliography style;
  - `\clearpage`, then `\makeappendix`, with example subsections Training Details, Additional Figures, and Additional Tables.

## Grading rubric

All graded parts, except participation questions (pass/fail) and methodology assignments (numeric scores), use an A/B/C/F scale with no plus or minus. Summary of each grade:

| Grade | Points | Summary |
| --- | --- | --- |
| A | 4.0 | The task is done accurately, completely, and clearly. Code is clear, effective, and efficient. Writing is concise, pitched at the right level, and correct. |
| B | 3.0 | The task is done well but is missing some completeness or clarity. Code runs but falls short on clarity, effectiveness, or efficiency. Writing is logical and mostly correct but lacks clarity or accuracy. |
| C | 2.0 | The task is partly done, with large gaps in completeness and clarity. Code exists but is below the standard expected of a graduating data science senior. Writing has major clarity or correctness problems. |
| F | 0.0 | The task is mostly not done. Code is incomplete, unstructured, and unclear. Writing lacks the information needed to understand the work. |

The rubric also has a criterion for oral components, which the Q1 Project does not have.

For the course grade, A, B, C, and F count as 4, 3, 2, and 0, weighted by component. A numerical grade guarantees at least the letter grade it converts to, and a grade between two letters guarantees the lower one.

## Contradictions and unclear points in the pages

- The Q1 page says to read a linked page "for what to expect in this checkpoint". That link goes to the Week 5 TA check-in page, which describes a 20-minute TA meeting held Oct 26 to 30, not the report or code checkpoint.
- The syllabus table weights the Q1 components 20% methodology, 5% participation questions, 10% overall participation, 50% Q1 Project, and 15% Q2 proposal. Its worked grade example uses 10%, 5%, 5%, 65%, and 15% instead.
- The syllabus page is for 2026-27, but its Letter Grades section says the DSC 180A grade comes at the end of Fall 2025 and the DSC 180B grade at the end of Winter 2026.
- The template's link labeled "Methodology Lesson 7" points to `assignments/methodology/05/`. Both of its lesson links omit the `2026-27/` path the rest of the course site uses.
- The Q1 page refers to dependency management as "Lesson 8 (to come)" without a link.
