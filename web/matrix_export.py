"""Portable evidence tables with text-only spreadsheet cells."""

import csv
import io
import re
import zipfile
from xml.sax.saxutils import escape

from fastapi import HTTPException, Response


def description(cell, lookup):
    lines = []
    if cell.get("memo"):
        lines.append("个人判断 · " + cell["memo"])
    if cell.get("stale"):
        lines.append("来源已变动，需重新核对")
    if not cell.get("sources"):
        lines.append("尚缺证据")
    for uid in cell.get("sources", []):
        source = lookup[uid]
        lines.append(source["kind"] + " · " + source["claim"] + " (" + uid + ")")
        if "page" in source:
            lines.append("图表 · 第 %d 页" % source["page"])
        for item in source["excerpts"]:
            lines.append("原文 · 第 %d 页 · %s" % (item["page"], item["quote"]))
    return "\n".join(lines)


def workbook(rows):
    ns = "http://schemas.openxmlformats.org"
    main = ns + "/spreadsheetml/2006/main"
    rel = ns + "/officeDocument/2006/relationships"
    types = "application/vnd.openxmlformats-officedocument.spreadsheetml."

    def links(name, target):
        return f'<Relationships xmlns="{ns}/package/2006/relationships"><Relationship Id="rId1" Type="{rel}/{name}" Target="{target}"/></Relationships>'

    def cell(text):
        text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ufffe\uffff]", "", text)
        if len(text.encode("utf-16-le")) > 65534:
            raise HTTPException(422, "单元格超出 Excel 长度限制，请导出 CSV。")
        return '<c t="inlineStr"><is><t xml:space="preserve">' + escape(text) + "</t></is></c>"

    data = "".join("<row>" + "".join(map(cell, row)) + "</row>" for row in rows)
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(
            "[Content_Types].xml",
            f"""<Types xmlns="{ns}/package/2006/content-types">
        <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
        <Default Extension="xml" ContentType="application/xml"/>
        <Override PartName="/xl/workbook.xml" ContentType="{types}sheet.main+xml"/>
        <Override PartName="/xl/worksheets/sheet1.xml" ContentType="{types}worksheet+xml"/></Types>""",
        )
        archive.writestr("_rels/.rels", links("officeDocument", "xl/workbook.xml"))
        archive.writestr("xl/_rels/workbook.xml.rels", links("worksheet", "worksheets/sheet1.xml"))
        archive.writestr(
            "xl/workbook.xml",
            f'<workbook xmlns="{main}" xmlns:r="{rel}"><sheets><sheet name="证据矩阵" sheetId="1" r:id="rId1"/></sheets></workbook>',
        )
        archive.writestr(
            "xl/worksheets/sheet1.xml",
            f'<worksheet xmlns="{main}"><sheetViews><sheetView workbookViewId="0"><pane xSplit="1" ySplit="1" topLeftCell="B2" activePane="bottomRight" state="frozen"/></sheetView></sheetViews><cols><col min="1" max="51" width="46" customWidth="1"/></cols><sheetData>{data}</sheetData></worksheet>',
        )
    return out.getvalue()


def export(data, fmt):
    dims = data["dimensions"]
    rows = [["论文", *dims]]
    for p in data["papers"]:
        cells = data["cells"][p["id"]]
        rows.append(
            [p["title"], *(description(cells.get(dim, {}), data["sources"]) for dim in dims)]
        )
    if fmt == "xlsx":
        body = workbook(rows)
        mime = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    elif fmt == "csv":
        out = io.StringIO(newline="")
        writer = csv.writer(out)
        for row in rows:
            writer.writerow(
                ["'" + v if v.lstrip().startswith(("=", "+", "-", "@")) else v for v in row]
            )
        body = ("\ufeff" + out.getvalue()).encode()
        mime = "text/csv"
    else:

        def line(row):
            return (
                "| "
                + " | ".join(
                    escape(v)
                    .replace("\\", "\\\\")
                    .replace("|", "\\|")
                    .replace("\r", "")
                    .replace("\n", "<br>")
                    for v in row
                )
                + " |"
            )

        rows.insert(1, ["---"] * len(rows[0]))
        body = ("\n".join(map(line, rows)) + "\n").encode()
        mime = "text/markdown"
    return Response(
        body,
        media_type=mime,
        headers={"Content-Disposition": f'attachment; filename="matrix.{fmt}"'},
    )
