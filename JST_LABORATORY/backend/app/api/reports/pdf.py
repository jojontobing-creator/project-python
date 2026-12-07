"""PDF report export API."""
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from ...services.report_service import ReportService

router = APIRouter(prefix="/api/reports", tags=["reports"])


@router.get("/{experiment_id}/pdf")
def download_pdf_report(experiment_id: int):
    try:
        path = ReportService().generate_pdf(experiment_id)
        return FileResponse(
            path=str(path),
            media_type="application/pdf",
            filename=path.name,
        )
    except Exception as exc:
        raise HTTPException(status_code=404, detail=str(exc))
