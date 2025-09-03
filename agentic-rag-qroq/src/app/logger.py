import logging
import uuid

logger = logging.getLogger("app")
handler = logging.StreamHandler()
formatter = logging.Formatter(
    "%(asctime)s | %(levelname)s | %(request_id)s | %(message)s"
)
handler.setFormatter(formatter)
logger.addHandler(handler)
logger.setLevel(logging.INFO)

class RequestAdapter(logging.LoggerAdapter):
    def process(self, msg, kwargs):
        request_id = kwargs.pop("request_id", str(uuid.uuid4())[:8])
        kwargs["extra"] = {"request_id": request_id}
        return msg, kwargs

app_logger = RequestAdapter(logger, {})
