# Copyright 2026 MCP-RLM Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

from mcp_rlm.training.verl_reward import compute_score as mcp_rlm_compute_score
from verl.workers.reward_manager import register
from verl.workers.reward_manager.naive import NaiveRewardManager


@register('mcp_rlm')
class MCPRLMRewardManager(NaiveRewardManager):
    """NaiveRewardManager variant pre-wired with MCP-RLM trajectory reward."""

    def __init__(self, tokenizer, num_examine, compute_score=None, reward_fn_key='data_source') -> None:
        super().__init__(
            tokenizer=tokenizer,
            num_examine=num_examine,
            compute_score=compute_score or mcp_rlm_compute_score,
            reward_fn_key=reward_fn_key,
        )
