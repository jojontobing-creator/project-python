"""PDF and Excel report generation service using PyMuPDF and OpenPyXL."""
from pathlib import Path
from typing import Any, Dict
import pymupdf
import openpyxl
from openpyxl.styles import Font, PatternFill

from ..config import REPORT_DIR
from ..database.repositories.experiment_repo import ExperimentRepository


class ReportService:
    def __init__(self) -> None:
        self.exp_repo = ExperimentRepository()

    def generate_pdf(self, experiment_id: int) -> Path:
        exp = self.exp_repo.get_by_id(experiment_id)
        if not exp:
            raise ValueError(f"Eksperimen {experiment_id} tidak ditemukan.")
        traces = self.exp_repo.get_traces(experiment_id)

        out_path = REPORT_DIR / f"laporan_eksperimen_{experiment_id}.pdf"
        doc = pymupdf.open()
        page = doc.new_page()

        y = 48
        page.insert_text((48, y), "JST LABORATORY — LAPORAN EKSPERIMEN", fontsize=16, fontname="helv", color=(0.05, 0.16, 0.35))
        y += 24
        page.insert_text((48, y), f"Eksperimen #{exp['id']}: {exp['name']}", fontsize=12, fontname="helv")
        y += 18
        lines = [
            f"Metode JST   : {exp['method_name']} ({exp['method_id']})",
            f"Dataset      : {exp['dataset_name']}",
            f"Arsitektur   : {exp['architecture']}",
            f"Epoch        : {exp['epochs_run']} / {exp['max_epochs']}",
            f"Akurasi      : {exp['accuracy']}%",
            f"Loss Akhir   : {exp['loss']}",
            f"Status       : {exp['status']}",
            "",
            "Metrik Evaluasi:",
        ]
        for k, v in (exp.get("metrics") or {}).items():
            lines.append(f"  - {k}: {v}")

        lines.append("")
        lines.append("Ringkasan Langkah Perhitungan (Trace Terakhir):")
        if traces:
            last_t = traces[-1]
            for st in last_t.get("steps", []):
                lines.append(f"  {st['step_no']}. {st['title']} -> {st['result']}")
                lines.append(f"     Substitusi: {st['substitution_text'][:95]}")

        for line in lines:
            if y > 780:
                page = doc.new_page()
                y = 48
            page.insert_text((48, y), line, fontsize=10, fontname="helv")
            y += 16

        doc.save(str(out_path))
        doc.close()
        return out_path

    def generate_excel(self, experiment_id: int) -> Path:
        exp = self.exp_repo.get_by_id(experiment_id)
        if not exp:
            raise ValueError(f"Eksperimen {experiment_id} tidak ditemukan.")
        traces = self.exp_repo.get_traces(experiment_id)

        out_path = REPORT_DIR / f"laporan_eksperimen_{experiment_id}.xlsx"
        wb = openpyxl.Workbook()

        # Sheet 1: Ringkasan
        ws = wb.active
        ws.title = "Ringkasan"
        header_fill = PatternFill(start_color="0F294A", end_color="0F294A", fill_type="solid")
        header_font = Font(color="FFFFFF", bold=True)

        ws.append(["Parameter", "Nilai"])
        for cell in ws[1]:
            cell.fill = header_fill
            cell.font = header_font

        summary_rows = [
            ("ID Eksperimen", exp["id"]),
            ("Nama", exp["name"]),
            ("Metode JST", exp["method_name"]),
            ("Dataset", exp["dataset_name"]),
            ("Arsitektur", exp["architecture"]),
            ("Epoch", f"{exp['epochs_run']} / {exp['max_epochs']}"),
            ("Akurasi (%)", exp["accuracy"]),
            ("Loss Akhir", exp["loss"]),
            ("Status", exp["status"]),
        ]
        for k, v in summary_rows:
            ws.append([k, v])
        for k, v in (exp.get("metrics") or {}).items():
            ws.append([f"Metrik: {k}", v])

        # Sheet 2: Kurva Pelatihan
        ws_curve = wb.create_sheet("Kurva Pelatihan")
        vis = exp.get("result", {}).get("visualizations", {})
        lc = vis.get("loss_curve", {})
        ac = vis.get("accuracy_curve", {})
        ws_curve.append(["Epoch", "Train Loss", "Val Loss", "Train Acc", "Val Acc"])
        for cell in ws_curve[1]:
            cell.fill = header_fill
            cell.font = header_font
        epochs = lc.get("epochs", [])
        tl = lc.get("train_loss", [])
        vl = lc.get("val_loss", [])
        ta = ac.get("train_acc", [])
        va = ac.get("val_acc", [])
        for i, ep in enumerate(epochs):
            ws_curve.append([
                ep,
                tl[i] if i < len(tl) else None,
                vl[i] if i < len(vl) else None,
                ta[i] if i < len(ta) else None,
                va[i] if i < len(va) else None,
            ])

        # Sheet 3: Trace Perhitungan Neuron
        ws_trace = wb.create_sheet("Trace Perhitungan")
        ws_trace.append(["Epoch", "Neuron", "Layer", "Net Input", "Aktivasi", "Target", "Error", "Delta", "Substitusi"])
        for cell in ws_trace[1]:
            cell.fill = header_fill
            cell.font = header_font
        for t in traces:
            for n in t.get("neurons", []):
                ws_trace.append([
                    t.get("epoch"),
                    n.get("id"),
                    n.get("layer"),
                    n.get("net_input"),
                    n.get("activation"),
                    n.get("target"),
                    n.get("error"),
                    n.get("delta"),
                    n.get("substitution"),
                ])

        wb.save(str(out_path))
        return out_path
