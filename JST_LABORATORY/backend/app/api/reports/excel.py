"""Excel report export API."""
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from ...services.report_service import ReportService

router = APIRouter(prefix="/api/reports", tags=["reports"])


@router.get("/{experiment_id}/excel")
def download_excel_report(experiment_id: int):
    try:
        path = ReportService().generate_excel(experiment_id)
        return FileResponse(
            path=str(path),
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            filename=path.name,
        )
    except Exception as exc:
        raise HTTPException(status_code=404, detail=str(exc))
