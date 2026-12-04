# Research Assistant Agent — Architecture & Design Write-Up

## 1. Architecture Diagram

```text
                       +---------+
                       |  START  |
                       +----+----+
                            |
                            v
                     +--------------+
                     |   planner    |
                     +------+-------+
                            |
            [route_after_planner]
               /                  \
      (valid query)          (empty/invalid)
             /                      \
            v                        v
     +--------------+         +--------------+
     |  researcher  |<--+     |   fallback   |
     +------+-------+   |     +------+-------+
            |           |            |
   [route_after_researcher]          |
      /         |       |            |
 (error)   (sufficient) +-(retry < 2)
    |           |                    |
    |           v                    |
    |    +--------------+            |
    |    |  responder   |            |
    |    +------+-------+            |
    |           |                    |
    +-----------+--------------------+
                |
                v
           +---------+
           |   END   |
           +---------+