"""Message prototypes for EFF extractors."""
from typing import Dict, List, Union


class DefaultExtractingMessage(object):
    """
    message used during extraction
    """

    def __init__(
        self,
        tileid: str,
        sources: Dict,
        error: Union[List[Dict[str, str]], None] = None,
        **entries,
    ):
        self.tileid = tileid
        self.sources = sources
        self.error = error if error is not None else []
        # other params
        self.__dict__.update(entries)
        self._update_parameters()

    @classmethod
    def from_message(
        cls, msg: "DefaultExtractingMessage"
    ) -> "DefaultExtractingMessage":
        n_msg = cls(msg.tileid, msg.sources)
        n_msg.merge_with_message(msg)
        return n_msg

    def merge_with_message(self, msg: "DefaultExtractingMessage") -> None:
        self.__dict__.update(msg.__dict__)

    def merge_unseen_with_message(self, msg):
        self.__dict__.update(
            {k: s for k, s in msg.__dict__.items() if k not in self.__dict__}
        )

    def _update_parameters(self):
        pass

    def update_from_dictionary(self, info: Dict) -> None:
        for k in info:
            if "__" not in k:
                s = info[k]
                self.__dict__.update({k: s})

    def add_unseen_from_dictionary(self, info: Dict) -> None:
        for k in info:
            if "__" not in k and k not in self.__dict__:
                s = info[k]
                self.__dict__.update({k: s})

    def copy(self):
        className = self.__class__
        cls = className(self.tileid, self.sources, self.error)
        cls.update_from_dictionary(self.__dict__)
        return cls

    def __str__(self) -> str:
        return str(self.__dict__)

    def __contains__(self, item):
        return item in self.__dict__

    def __add__(self, other):
        if other:
            self.merge_with_message(other)


class EFFExtractionMessage(DefaultExtractingMessage):
    def __init__(
        self,
        tile_id,
        sources,
        input_data=None,
        runid=None,
        feature_type=None,
        feature_subtype=None,
        feature_output_layer=None,
        viz_output_layer=None,
        feature_output_bucket=None,
        feature_output_prefix=None,
        s3_msg_content=None,
        olp_logger=None,
        error=None,
        filtered_skip=False,
    ):
        if feature_subtype is None:
            feature_subtype = []
        super().__init__(
            tile_id,
            sources,
            error,
            **{
                "runid": runid,
                "input_data": input_data,
                "feature_type": feature_type,
                "feature_subtype": feature_subtype,
                "feature_output_layer": feature_output_layer,
                "viz_output_layer": viz_output_layer,
                "feature_output_bucket": feature_output_bucket,
                "feature_output_prefix": feature_output_prefix,
                "s3_msg_content": s3_msg_content,
                "olp_logger": olp_logger,
                "filtered_skip": filtered_skip,
            },
        )
