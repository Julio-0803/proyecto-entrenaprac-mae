"""
postprocessing.py
"""

import numpy as np
import pandas as pd
import os

DIST_GE = [
    0,
    0.035,
    0.087,
    0.237,
    0.393,
    0.529,
    0.664,
    0.787,
    0.862,
    0.95,
    1.0
]


def get_groups(scores, df_post):

    df_post = df_post.copy()

    df_post["prob"] = scores

    df_post["prob_frescura"] = np.where(
        df_post["grp_campecs06m"] == 0, 0.066,
        np.where(
            df_post["grp_campecs06m"] == 1, 0.028,
            np.where(
                df_post["grp_campecs06m"] == 2, 0.022,
                np.where(
                    df_post["grp_campecs06m"] == 3,
                    0.008,
                    0.004
                )
            )
        )
    )

    df_post["prob_value_contact"] = (
        df_post["prob_value_contact"]
        .fillna(0.000001)
    )

    df_post["puntuacion_tlv"] = (
        df_post["prob"]
        * df_post["prob_value_contact"]
        * np.log(df_post["monto"] + 1)
        * df_post["prob_frescura"]
    )

    df_post["grupo_ejec_tlv"] = pd.qcut(
        df_post["puntuacion_tlv"],
        q=DIST_GE,
        labels=[10, 9, 8, 7, 6, 5, 4, 3, 2, 1]
    )

    return df_post


def run_postprocessing(
    scores,
    df_post,
    output_path=None
):

    result = get_groups(
        scores,
        df_post
    )

    if output_path:

        os.makedirs(
            "data/postprocessed",
            exist_ok=True
        )

        result.to_csv(
            output_path,
            index=False
        )

    return result


def save_replica(
    df_post,
    table,
    partition
):

    os.makedirs(
        "data/replica",
        exist_ok=True
    )

    replica = pd.DataFrame()

    replica["codmes"] = partition
    replica["tipdoc"] = df_post["tip_doc"]
    replica["coddoc"] = df_post["codunicocli"]

    replica["puntuacion"] = (
        df_post["puntuacion_tlv"]
    )

    replica["modelo"] = table

    replica["grupo_ejec"] = (
        df_post["grupo_ejec_tlv"]
    )

    replica["score"] = df_post["prob"]

    replica.to_csv(
        "data/replica/replica_pipe.txt",
        sep="|",
        index=False
    )