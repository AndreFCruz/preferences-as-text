from dataclasses import dataclass
from typing import ClassVar, Callable

import numpy as np
from scipy.sparse import csr_matrix, vstack

from ..generic_data import BaseUser, UserType, BaseInteraction


@dataclass
class InteractionsMatrix:
    """A sparse matrix of user-item interactions.

    This class maintains a CSR sparse matrix representing numeric interaction
    strengths between users and items, along with mappings between external
    IDs and internal row/column indices.
    """
    user_item_matrix: csr_matrix
    user_id_to_index: dict[str, int]
    item_id_to_index: dict[str, int]
    index_to_user_id: dict[int, str]
    index_to_item_id: dict[int, str]

    MISSING_INTERACTION: ClassVar[int] = 0

    @staticmethod
    def get_interaction_strength(interaction: BaseInteraction) -> float:
        """Default value getter for interactions.
        Treats presence as unary implicit feedback (1.0 if the item is rated, 0.0 otherwise).
        Uses ``interaction.is_item_rated`` which safely handles ``None`` ratings.

        Returns
        -------
        float
            The numeric value of the interaction.
        """
        return 1.0 if interaction.is_item_rated else 0.0

    @classmethod
    def construct_from_users(
        cls,
        train_users: list[BaseUser],
        *,
        value_getter: Callable[[BaseInteraction], float] | None = None,
    ) -> "InteractionsMatrix":
        """Construct a sparse user-item interaction matrix from users.

        Parameters
        ----------
        train_users : list of BaseUser
            Users whose interactions will populate the matrix. Must not be of
            type ``UserType.EVAL``.
        value_getter : callable, optional
            Function mapping a ``BaseInteraction`` to a numeric value. If not
            provided, defaults to ``get_interaction_strength`` which treats
            presence as unary implicit feedback (1.0 if the item is rated,
            0.0 otherwise).

        Returns
        -------
        InteractionsMatrix
            The interactions matrix with user/item ID↔index mappings.

        Raises
        ------
        ValueError
            If an EVAL user is included, or if no interactions are found, or if
            the value for an interaction cannot be determined.
        """
        # Guard against accidental use of EVAL users in training
        if any(u.user_type == UserType.EVAL for u in train_users):
            raise ValueError(
                "InteractionsMatrix cannot be constructed from EVAL users; "
                "use eval-set PROFILE users or train-set FULL/PROFILE users."
            )

        if value_getter is None:
            value_getter = InteractionsMatrix.get_interaction_strength

        # Collect all values and build unique user/item sets
        interactions_data: list[tuple[str, str, float]] = []
        unique_users = set()
        unique_items = set()

        for user in train_users:
            user_id = user.get_user_id()
            unique_users.add(user_id)

            for interaction in user.get_interactions_sorted():
                item_id = interaction.get_item_id()
                value = value_getter(interaction)

                unique_items.add(item_id)
                interactions_data.append((user_id, item_id, value))

        if not interactions_data:
            raise ValueError("No interactions with numeric values found in training users")

        # Create mappings between IDs and indices
        user_id_to_index = {user_id: idx for idx, user_id in enumerate(sorted(unique_users))}
        item_id_to_index = {item_id: idx for idx, item_id in enumerate(sorted(unique_items))}

        # Create reverse mappings
        index_to_user_id = {idx: user_id for user_id, idx in user_id_to_index.items()}
        index_to_item_id = {idx: item_id for item_id, idx in item_id_to_index.items()}

        # Convert ratings to matrix format
        row_indices = [user_id_to_index[user_id] for user_id, _, _ in interactions_data]
        col_indices = [item_id_to_index[item_id] for _, item_id, _ in interactions_data]
        values = [value for _, _, value in interactions_data]

        # Create sparse matrix
        user_item_matrix = csr_matrix(
            (values, (row_indices, col_indices)),
            shape=(len(unique_users), len(unique_items)),
            dtype=np.float32,
        )

        return cls(
            user_item_matrix=user_item_matrix,
            user_id_to_index=user_id_to_index,
            item_id_to_index=item_id_to_index,
            index_to_user_id=index_to_user_id,
            index_to_item_id=index_to_item_id
        )

    def construct_user_interactions_row(
        self,
        user: BaseUser,
        *,
        value_getter: Callable[[BaseInteraction], float] | None = None,
    ) -> np.ndarray:
        """Construct a dense row of user-item interactions for a given user.

        Only interactions for items already present in this matrix are included.

        Parameters
        ----------
        user : BaseUser
            User object containing chronological interactions.
        value_getter : callable, optional
            Function mapping a ``BaseInteraction`` to a numeric value. If not
            provided, defaults to ``get_interaction_strength`` which treats
            presence as unary implicit feedback (1.0 if the item is rated,
            0.0 otherwise).

        Returns
        -------
        np.ndarray
            Dense vector of length n_items with interaction strengths (missing
            interactions filled with ``MISSING_INTERACTION``).
        """
        # Prepare output row
        row = np.zeros(len(self.item_id_to_index), dtype=np.float32)
        row.fill(self.MISSING_INTERACTION)

        if value_getter is None:
            value_getter = InteractionsMatrix.get_interaction_strength

        # Fill interactions for items that exist in this matrix
        for interaction in user.get_interactions_sorted():
            item_idx = self.item_id_to_index.get(interaction.get_item_id())
            if item_idx is None:
                # Ignore items unseen during matrix construction
                continue

            value = value_getter(interaction)
            if value is None:
                # Caller indicates this interaction should be ignored
                continue

            row[item_idx] = value

        return row

    def get_user_index(
        self,
        user_id: str,
        *,
        add_if_missing: bool = False,
        raise_missing_user_error: bool = True,
    ) -> int:
        """Get the index of a user in the interactions matrix.

        If the user is not present and `add_if_missing` is True, a new row is added to the matrix.
        """
        # Validate the input parameters
        if add_if_missing and raise_missing_user_error:
            # Cannot have both values set to True, but any other combination is allowed
            raise ValueError(
                f"Cannot both add and raise an error on missing user "
                f"({add_if_missing=}; {raise_missing_user_error=})"
            )

        user_index = self.user_id_to_index.get(user_id)
        if user_index is None:
            if add_if_missing:
                user_index = len(self.user_id_to_index)
                self.user_id_to_index[user_id] = user_index
                self.index_to_user_id[user_index] = user_id
            elif raise_missing_user_error:
                raise ValueError(f"User {user_id} not found in interactions matrix")
            else:
                return None
        return user_index

    def update_user_interactions(
        self,
        user_id: str,
        interactions_row: np.ndarray,
        add_if_missing: bool = True,
    ) -> None:
        """Update the interactions matrix with a new row of user interactions.

        Parameters
        ----------
        user_id : str
            The ID of the user whose interactions are being updated.
        interactions_row : np.ndarray
            A dense row of interactions with shape (n_items,) where n_items
            equals the number of columns in the user_item_matrix.
        add_if_missing : bool
            If True, add a new row to the matrix if the user is not present.
            If False, raise an error if the user is not present.

        Raises
        ------
        ValueError
            If interactions_row.shape[0] != user_item_matrix.shape[1]
        """
        # Verify the input dimensions
        if interactions_row.shape[0] != self.user_item_matrix.shape[1]:
            raise ValueError(
                f"Interactions row has {interactions_row.shape[0]} elements, "
                f"but expected {self.user_item_matrix.shape[1]} (number of items in matrix)"
            )

        # Get the user index
        user_idx = self.get_user_index(
            user_id,
            add_if_missing=add_if_missing,
            raise_missing_user_error=not add_if_missing,
        )

        # If the user is new, we need to extend the matrix
        if user_idx >= self.user_item_matrix.shape[0]:
            old_matrix = self.user_item_matrix
            # Create an empty matrix for the new rows
            new_rows_count = user_idx + 1 - old_matrix.shape[0]
            empty_rows = csr_matrix((new_rows_count, old_matrix.shape[1]), dtype=np.float32)
            # Stack the matrices vertically
            new_matrix = vstack([old_matrix, empty_rows])
            self.user_item_matrix = new_matrix

        # Convert dense row to sparse format for efficient updates
        non_zero_indices = np.where(
            interactions_row != self.MISSING_INTERACTION
        )[0]
        values = interactions_row[non_zero_indices]

        # Update the user-item matrix with the new interactions
        if len(non_zero_indices) > 0:
            self.user_item_matrix[user_idx, non_zero_indices] = values
