from typing import Dict, Tuple
import json

from ..structures import DefaultExtractingMessage, EFFExtractionMessage
from ..eff_logger import eff_logger
from . import (
    DefaultExecutor,
    DefaultFileMapper,
)


class EffFeatureExecutor(DefaultExecutor):
    def process_single_msg_mem(
        self, data: DefaultExtractingMessage
    ) -> Tuple[Dict, Dict]:
        """Run extractors on single message."""
        messages = {}
        for name, extractor in self.extractors.items():
            eff_logger.info("--------------------> running extractor: " + name)
            messages.update({name: extractor.run_inference(data)})
        # post processing
        map_of_substances = {}
        for name, extractor in self.extractors.items():
            substances = extractor.run_post_processing(messages[name])
            map_of_substances.update({name: substances})
        return map_of_substances, messages

    def process_single_msg(
        self, data: DefaultExtractingMessage
    ) -> DefaultFileMapper:
        """Run extractors on single message and save results to local files."""
        map_of_substances, messages = self.process_single_msg_mem(data)
        file_mapper = DefaultFileMapper(data.tileid, data.local_output_dir)
        for name, extractor in self.extractors.items():
            if name in map_of_substances:
                local_mapper = extractor.save_inference(
                    map_of_substances[name], messages[name]
                )
                if local_mapper:
                    file_mapper += local_mapper
        return file_mapper

    def _send_back_message(
        self, tile_id: str, response_content: dict, status="FAILURE"
    ):
        response_content["extractorStatus"] = status

        # Placeholder for road presence tile filtering check status
        # TODO: change name to roadFilterStatus.
        response_content["roadboundaryFilterStatus"] = "DISABLED"

        if self.data_loader.output_topic is not None:
            self.data_loader.output_topic.publish(
                Message=json.dumps(response_content)
            )
            eff_logger.info(
                f"tile_id={tile_id}, push return message with status={status}"
            )

    def postprocess_plain_success_msg(self, msg: EFFExtractionMessage):
        msg.s3_msg_content["featureSubtypesFound"] = []
        msg.s3_msg_content["errors"] = msg.error
        self._send_back_message(msg.tileid, msg.s3_msg_content, "SUCCESS")

    def post_processing_skipped_msg(self, msg, status="FILTERED_SKIP"):
        self._send_back_message(msg.tileid, msg.s3_msg_content, status)

    def post_processing_failed_msg(self, exception, msg, status="FAILURE"):
        eff_logger.error(
            f"❌ Failed processing messages for {msg.tileid}!!!"
            f"Error message: {exception}"
        )
        msg.error.append({"EXECUTOR": f"{status}:{exception}"})
        msg.s3_msg_content["errors"] = msg.error
        msg.s3_msg_content["run_exception"] = f"{exception}"
        self._send_back_message(msg.tileid, msg.s3_msg_content, status)
